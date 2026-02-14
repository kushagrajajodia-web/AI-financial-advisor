#It fetches Indian mutual fund NAV data from an API, computes returns (1Y, 3Y, 5Y, since inception), and bulk loads them into a PostgreSQL database.

import requests
import pandas as pd
import time
from tqdm import tqdm
from sqlalchemy import create_engine
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from io import StringIO
import psycopg2
import warnings
import logging
from threading import Lock
import random

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Postgres connection with optimized settings
engine = create_engine(
    "postgresql+psycopg2://postgres:kolkata@localhost:2000/advisor_ai",
    pool_size=50,
    max_overflow=20,
    pool_pre_ping=True,
    pool_recycle=1800
)

# Optimized constants - reduced to prevent rate limiting
MF_LIST_URL = "https://api.mfapi.in/mf"
MF_HISTORY_URL = "https://api.mfapi.in/mf/{scheme_code}"
MAX_WORKERS = 10  # Reduced from 50 to prevent overwhelming the API
BATCH_SIZE = 5000
HTTP_BATCH_SIZE = 20  # Reduced from 100 to prevent rate limiting
CURRENT_YEAR = datetime.now().year
REQUEST_DELAY = 0.1  # Add small delay between requests
RETRY_ATTEMPTS = 5  # Increased retry attempts
TIMEOUT = 30  # Increased timeout

# Global lock for rate limiting
request_lock = Lock()
last_request_time = 0

def create_session():
    """Create a requests session with aggressive retry logic"""
    session = requests.Session()
    retry_strategy = Retry(
        total=RETRY_ATTEMPTS,
        backoff_factor=0.5,  # Increased backoff
        status_forcelist=[429, 500, 502, 503, 504, 408, 520, 521, 522, 523, 524],
        raise_on_status=False
    )
    adapter = HTTPAdapter(
        max_retries=retry_strategy, 
        pool_connections=20, 
        pool_maxsize=20
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    # Add headers to look more like a browser
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'application/json,text/plain,*/*',
        'Accept-Language': 'en-US,en;q=0.5',
        'Accept-Encoding': 'gzip, deflate',
        'Connection': 'keep-alive',
        'Upgrade-Insecure-Requests': '1',
    })
    
    return session

def rate_limited_request(session, url, max_retries=3):
    """Make rate-limited request with exponential backoff"""
    global last_request_time
    
    for attempt in range(max_retries):
        try:
            # Rate limiting
            with request_lock:
                current_time = time.time()
                time_since_last = current_time - last_request_time
                if time_since_last < REQUEST_DELAY:
                    time.sleep(REQUEST_DELAY - time_since_last)
                last_request_time = time.time()
            
            # Add random jitter to prevent thundering herd
            time.sleep(random.uniform(0.01, 0.05))
            
            response = session.get(url, timeout=TIMEOUT)
            
            if response.status_code == 200:
                return response
            elif response.status_code == 429:  # Rate limited
                wait_time = 2 ** attempt + random.uniform(0, 1)
                logger.warning(f"Rate limited, waiting {wait_time:.2f}s")
                time.sleep(wait_time)
                continue
            elif response.status_code in [500, 502, 503, 504]:  # Server errors
                wait_time = 2 ** attempt
                logger.warning(f"Server error {response.status_code}, waiting {wait_time}s")
                time.sleep(wait_time)
                continue
            else:
                logger.warning(f"HTTP {response.status_code} for {url}")
                return None
                
        except requests.exceptions.Timeout:
            logger.warning(f"Timeout on attempt {attempt + 1} for {url}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
        except requests.exceptions.RequestException as e:
            logger.warning(f"Request error on attempt {attempt + 1}: {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    
    return None

def _compute_cagr_vectorized(nav_series, date_series, years):
    """Ultra-fast vectorized cagr calculation"""
    if len(nav_series) < 2:
        return None
    
    try:
        latest_date = date_series.iloc[-1]
        past_date = latest_date - pd.DateOffset(years=years)
        past_idx = date_series.searchsorted(past_date)
        if past_idx >= len(nav_series):
            return None
            
        latest_nav = nav_series.iloc[-1]
        past_nav = nav_series.iloc[past_idx]
        
        if past_nav <= 0:
            return None
            
        return round(((latest_nav / past_nav) ** (1 / years) - 1) * 100, 2)
    except:
        return None

def _compute_return_since_inception_vectorized(nav_series, date_series):
    """Ultra-fast vectorized since inception return"""
    if len(nav_series) < 2:
        return None
        
    try:
        total_days = (date_series.iloc[-1] - date_series.iloc[0]).days
        if total_days <= 0:
            return None
            
        total_years = total_days / 365.25
        first_nav = nav_series.iloc[0]
        latest_nav = nav_series.iloc[-1]
        
        if first_nav <= 0:
            return None
            
        return round(((latest_nav / first_nav) ** (1 / total_years) - 1) * 100, 2)
    except:
        return None

def _process_scheme_with_retry(scheme_code, scheme_name, session):
    """Process scheme with comprehensive error handling and retries"""
    url = MF_HISTORY_URL.format(scheme_code=scheme_code)
    
    try:
        response = rate_limited_request(session, url, max_retries=RETRY_ATTEMPTS)
        if not response:
            return None, f"Failed to get response for {scheme_code}"
        
        try:
            data = response.json().get("data", [])
        except ValueError:
            return None, f"Invalid JSON for {scheme_code}"
        
        if not data:
            return None, f"No data for {scheme_code}"

        navs = []
        dates = []
        
        for item in data:
            try:
                nav = float(item.get('nav', 0))
                date_str = item.get('date', '')
                if nav > 0 and date_str:
                    date = pd.to_datetime(date_str)
                    navs.append(nav)
                    dates.append(date)
            except (ValueError, TypeError):
                continue
                
        if len(navs) < 2:
            return None, f"Insufficient data points for {scheme_code}"

        nav_series = pd.Series(navs, dtype='float32')
        date_series = pd.Series(dates)
        
        # Sort by date
        sort_idx = date_series.argsort()
        nav_series = nav_series.iloc[sort_idx]
        date_series = date_series.iloc[sort_idx]
        
        last_date = date_series.iloc[-1].date()
        if last_date.year < CURRENT_YEAR:
            return None, f"Outdated data for {scheme_code}"

        result = {
            "scheme_code": int(scheme_code),
            "scheme_name": scheme_name,
            "latest_nav": float(nav_series.iloc[-1]),
            "last_updated": last_date,
            "return_1y_pct": _compute_cagr_vectorized(nav_series, date_series, 1),
            "return_3y_pct_cagr": _compute_cagr_vectorized(nav_series, date_series, 3),
            "return_5y_pct_cagr": _compute_cagr_vectorized(nav_series, date_series, 5),
            "return_since_inception_pct_cagr": _compute_return_since_inception_vectorized(nav_series, date_series),
        }
        
        return result, None
        
    except Exception as e:
        return None, f"Exception for {scheme_code}: {str(e)}"

def copy_to_postgres(df, table_name):
    """Use PostgreSQL COPY for ultra-fast insertion"""
    if df.empty:
        logger.warning("Empty DataFrame, skipping database insertion")
        return
        
    conn = engine.raw_connection()
    try:
        cursor = conn.cursor()
        
        # Create table if not exists
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS mutual_funds_master (
                scheme_code INTEGER PRIMARY KEY,
                scheme_name TEXT,
                latest_nav FLOAT,
                last_updated DATE,
                return_1y_pct FLOAT,
                return_3y_pct_cagr FLOAT,
                return_5y_pct_cagr FLOAT,
                return_since_inception_pct_cagr FLOAT
            )
        """)
        
        # Clear existing data
        cursor.execute("TRUNCATE TABLE mutual_funds_master")
        
        # Convert DataFrame to CSV string
        output = StringIO()
        df.to_csv(output, index=False, header=False, sep='\t', na_rep='\\N')
        output.seek(0)
        
        # Use COPY for bulk insertion
        cursor.copy_from(
            file=output,
            table=table_name,
            sep='\t',
            null='\\N',
            columns=df.columns
        )
        
        conn.commit()
        logger.info(f"Successfully inserted {len(df)} records using COPY")
    except Exception as e:
        logger.error(f"Database insertion failed: {str(e)}")
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()

def load_mutual_funds_optimized(limit=None, max_workers=10):
    """Optimized mutual fund loader with reduced failures"""
    global MAX_WORKERS, HTTP_BATCH_SIZE
    MAX_WORKERS = max_workers
    
    print(f"🚀 Optimized Mode: {MAX_WORKERS} workers, {BATCH_SIZE} DB batch size, {HTTP_BATCH_SIZE} HTTP batch size")
    print(f"Request delay: {REQUEST_DELAY}s, Timeout: {TIMEOUT}s, Retry attempts: {RETRY_ATTEMPTS}")

    # Fetch scheme list with retries
    print("Fetching mutual fund schemes list...")
    session = create_session()
    schemes = None
    
    for attempt in range(3):
        try:
            response = rate_limited_request(session, MF_LIST_URL)
            if response:
                schemes = response.json()
                break
        except Exception as e:
            logger.error(f"Attempt {attempt + 1} failed to fetch scheme list: {str(e)}")
            if attempt < 2:
                time.sleep(5)
    
    session.close()
    
    if not schemes:
        logger.error("Failed to fetch scheme list after 3 attempts")
        return None
    
    print(f"Found {len(schemes)} total schemes")

    if limit:
        schemes = schemes[:limit]
        print(f"Processing limited to {limit} schemes")

    # Pre-filter and validate schemes
    valid_schemes = []
    for scheme in schemes:
        code = scheme.get("schemeCode")
        name = scheme.get("schemeName", "")
        if code and isinstance(code, (int, str)) and name:
            try:
                valid_schemes.append((int(code), name))
            except ValueError:
                continue

    print(f"Processing {len(valid_schemes)} valid scheme codes...")
    
    results = []
    failed_schemes = []
    processed_count = 0

    def process_batch(batch_schemes):
        """Process a batch of schemes with shared session"""
        batch_results = []
        batch_failures = []
        session = create_session()
        
        try:
            # Process schemes in the batch with controlled concurrency
            with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(batch_schemes))) as executor:
                future_to_scheme = {
                    executor.submit(_process_scheme_with_retry, code, name, session): (code, name)
                    for code, name in batch_schemes
                }
                
                for future in as_completed(future_to_scheme):
                    code, name = future_to_scheme[future]
                    try:
                        result, error = future.result()
                        if result:
                            batch_results.append(result)
                        else:
                            batch_failures.append((code, name, error))
                    except Exception as e:
                        batch_failures.append((code, name, f"Future exception: {str(e)}"))
        finally:
            session.close()
            
        return batch_results, batch_failures

    start_time = time.time()
    
    # Process in smaller batches with progress tracking
    total_batches = (len(valid_schemes) + HTTP_BATCH_SIZE - 1) // HTTP_BATCH_SIZE
    
    with tqdm(total=len(valid_schemes), desc="Processing schemes", unit="scheme") as pbar:
        for i in range(0, len(valid_schemes), HTTP_BATCH_SIZE):
            batch = valid_schemes[i:i+HTTP_BATCH_SIZE]
            batch_num = i // HTTP_BATCH_SIZE + 1
            
            logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} schemes)")
            
            try:
                batch_results, batch_failures = process_batch(batch)
                results.extend(batch_results)
                failed_schemes.extend(batch_failures)
                
                processed_count += len(batch)
                pbar.update(len(batch))
                
                # Update progress description
                success_rate = len(results) / processed_count * 100 if processed_count > 0 else 0
                pbar.set_postfix({
                    'Success': f'{len(results)}/{processed_count}',
                    'Rate': f'{success_rate:.1f}%'
                })
                
                # Log progress every 5 batches
                if batch_num % 5 == 0:
                    elapsed = time.time() - start_time
                    schemes_per_sec = processed_count / elapsed if elapsed > 0 else 0
                    logger.info(f"Progress: {processed_count}/{len(valid_schemes)} schemes processed. "
                              f"Success: {len(results)} ({success_rate:.1f}%), "
                              f"Failed: {len(failed_schemes)}, "
                              f"Speed: {schemes_per_sec:.1f} schemes/sec")
                
                # Brief pause between batches to prevent overwhelming the API
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Batch {batch_num} failed completely: {str(e)}")
                failed_schemes.extend([(code, name, f"Batch error: {str(e)}") for code, name in batch])
                processed_count += len(batch)
                pbar.update(len(batch))

    # Retry failed schemes once more with increased delays
    if failed_schemes and len(failed_schemes) < len(valid_schemes) * 0.5:
        logger.info(f"Retrying {len(failed_schemes)} failed schemes with increased delays...")
        
        retry_results = []
        retry_session = create_session()
        
        try:
            for code, name, prev_error in tqdm(failed_schemes[:100], desc="Retrying failed schemes"):  # Limit retries
                time.sleep(1)  # Longer delay for retries
                result, error = _process_scheme_with_retry(code, name, retry_session)
                if result:
                    retry_results.append(result)
                    logger.info(f"Successfully retried scheme {code}")
        finally:
            retry_session.close()
        
        results.extend(retry_results)
        logger.info(f"Retry successful for {len(retry_results)} additional schemes")

    if not results:
        logger.error("No valid data to insert")
        return None

    # Create optimized DataFrame
    logger.info("Creating DataFrame...")
    df = pd.DataFrame(results)
    
    # Optimize data types
    dtype_map = {
        'scheme_code': 'int32',
        'scheme_name': 'string',
        'latest_nav': 'float32',
        'return_1y_pct': 'float32',
        'return_3y_pct_cagr': 'float32',
        'return_5y_pct_cagr': 'float32',
        'return_since_inception_pct_cagr': 'float32'
    }
    
    for col, dtype in dtype_map.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype)
    
    # Remove duplicates and sort
    df = df.drop_duplicates(subset=['scheme_code']).sort_values('scheme_code')
    
    logger.info(f"Inserting {len(df)} records to PostgreSQL...")
    insert_start = time.time()
    
    try:
        # Split DataFrame into chunks for COPY
        for i in range(0, len(df), BATCH_SIZE):
            chunk = df[i:i+BATCH_SIZE]
            copy_to_postgres(chunk, "mutual_funds_master")
        
        insert_time = time.time() - insert_start
        total_time = time.time() - start_time
        
        success_rate = len(results) / len(valid_schemes) * 100
        
        print(f"\n✅ PROCESSING COMPLETE!")
        print(f"📊 Results Summary:")
        print(f"   • Total schemes processed: {len(valid_schemes)}")
        print(f"   • Successful: {len(results)} ({success_rate:.1f}%)")
        print(f"   • Failed: {len(valid_schemes) - len(results)} ({100-success_rate:.1f}%)")
        print(f"⏱  Timing:")
        print(f"   • Database insertion: {insert_time:.1f}s")
        print(f"   • Total processing time: {total_time:.1f}s")
        print(f"   • Average speed: {len(results)/total_time:.1f} successful funds/second")
        
        if len(failed_schemes) > 0:
            logger.info(f"First 5 failure reasons: {failed_schemes[:5]}")
        
    except Exception as e:
        logger.error(f"Database operation failed: {str(e)}")
        return None
    
    return df

def test_api_connectivity():
    """Test API connectivity and response time"""
    print("Testing API connectivity...")
    session = create_session()
    
    try:
        start = time.time()
        response = rate_limited_request(session, MF_LIST_URL)
        elapsed = time.time() - start
        
        if response:
            schemes = response.json()
            print(f"✅ API test successful: {len(schemes)} schemes in {elapsed:.2f}s")
            
            # Test a sample scheme
            if schemes:
                sample_code = schemes[0].get("schemeCode")
                start = time.time()
                test_response = rate_limited_request(session, MF_HISTORY_URL.format(scheme_code=sample_code))
                elapsed = time.time() - start
                
                if test_response:
                    test_data = test_response.json().get("data", [])
                    print(f"✅ Sample scheme test successful: {len(test_data)} data points in {elapsed:.2f}s")
                else:
                    print("❌ Sample scheme test failed")
        else:
            print("❌ API test failed")
            
    except Exception as e:
        print(f"❌ API test error: {str(e)}")
    finally:
        session.close()

if __name__ == "__main__":
    # Test connectivity first
    test_api_connectivity()
    
    # Run the optimized loader
    print("\nStarting optimized mutual funds loading...")
    df = load_mutual_funds_optimized()
    
    if df is not None:
        print(f"\n🎉 Successfully loaded {len(df)} mutual funds!")
    else:
        print("\n❌ Loading failed!")