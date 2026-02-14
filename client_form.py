from flask import Flask, render_template, request
import os
import json
from dotenv import load_dotenv
import google.generativeai as genai
from datetime import date
import psycopg2
import psycopg2.extras
import re
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()
app = Flask(__name__)

# Configure Gemini AI
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not set")
genai.configure(api_key=api_key)

# Database connection
def get_db_connection():
    """Get a PostgreSQL connection using explicitly defined local variables."""
    try:
        conn = psycopg2.connect(
            host="localhost",
            database="advisor_ai",
            user="postgres",
            password="kolkata",
            port="2000"
        )
        return conn
    except psycopg2.Error as e:
        logger.error(f"Database connection failed: {e}")
        raise

def save_client_profile(user_data):
    """Save client profile data to PostgreSQL database"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            INSERT INTO client_profiles 
            (full_name, age, marital_status, dependents, salary_income, net_worth, 
             debts, monthly_expenses, emergency_fund, investment_assets, time_horizon, 
             financial_goal, target_goal_amount, investment_experience, reaction_to_loss, 
             risk_tolerance, upcoming_expenses, existing_investments, additional_info)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING client_id
        """, (
            user_data['full_name'],
            int(user_data.get('age', 0)),  # Default to 0 if missing
            user_data.get('marital_status', ''),
            int(user_data.get('dependents', 0)),
            float(user_data.get('annual_income', 0)),
            float(user_data.get('net_worth', 0)),
            float(user_data.get('debts', 0)),
            float(user_data.get('monthly_expenses', 0)),
            float(user_data.get('emergency_fund', 0)),
            float(user_data.get('investment_amount', 0)),
            user_data.get('investment_horizon', ''),
            user_data.get('financial_goal', ''),
            float(user_data.get('target_goal_amount', 0)),
            user_data.get('investment_experience', ''),
            user_data.get('risk_response', ''),
            user_data.get('risk_tolerance', ''),
            user_data.get('upcoming_expenses', ''),
            user_data.get('existing_investments', ''),
            user_data.get('additional_info', '')
        ))
        
        client_id = cursor.fetchone()[0]
        conn.commit()
        logger.info(f"Client profile saved with ID: {client_id}")
        return client_id
        
    except (ValueError, psycopg2.Error) as e:
        conn.rollback()
        logger.error(f"Error saving client profile: {e}")
        raise
    finally:
        cursor.close()
        conn.close()

def run_query(sql: str) -> list:
    """Execute SQL query and return results as list of dictionaries with date converted to string."""
    conn = None
    try:
        conn = get_db_connection()
        with conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute(sql)
            results = cur.fetchall()
            # Convert date objects to string format
            for row in results:
                if 'last_updated' in row and isinstance(row['last_updated'], date):
                    row['last_updated'] = row['last_updated'].isoformat()
            return results if results else []
    except Exception as e:
        logger.error(f"Database query error: {e}")
        raise
    finally:
        if conn:
            conn.close()

def extract_sql_from_response(text):
    """Extract SQL code from Gemini response, removing markdown/code blocks."""
    if "```sql" in text:
        sql = text.split("```sql", 1)[1].split("```", 1)[0]
        return sql.strip()
    elif "```" in text:
        sql = text.split("```", 1)[1].split("```", 1)[0]
        return sql.strip()
    return text.strip()

def extract_json_from_response(text):
    """Extract JSON from Gemini response, removing markdown/code blocks."""
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match:
        json_str = json_match.group(0).strip()
        # Remove any leading/trailing markdown if present
        json_str = json_str.replace("```json", "").replace("```", "").strip()
        return json_str
    return text.strip()

def ask_gemini(user_data: dict, model_name="gemini-1.5-flash"):
    """Takes user form data, generates SQL using Gemini to query mutual fund data from Postgres,
    then uses Gemini to provide comprehensive financial advice based on profile and economic analysis."""
    schema_prompt = f"""
    You are a Postgres SQL expert.
    The table `mutual_funds_master` has columns: scheme_code, scheme_name, latest_nav, last_updated,
    return_1y_pct, return_3y_pct_cagr, return_5y_pct_cagr, return_since_inception_pct.

    The data is from AMFI website, stored in Postgres. There is no 'category' column. To filter by fund types,
    infer from scheme_name using LIKE conditions based on common naming conventions in Indian mutual funds:
    - For large cap: scheme_name LIKE '%Large Cap%'
    - For mid cap: scheme_name LIKE '%Mid Cap%'
    - For flexicap: scheme_name LIKE '%Flexicap%'
    - For fixed maturity or debt: scheme_name LIKE '%Fixed Maturity%' OR scheme_name LIKE '%Debt%'
    - For balanced/hybrid: scheme_name LIKE '%Hybrid%' OR scheme_name LIKE '%Balanced%'
    Adjust filters based on scheme_name patterns observed in the data.

    Based on the user's financial profile:
    {json.dumps(user_data, indent=2)}

    Generate a valid SQL query to fetch the most relevant mutual funds for this user.
    Consider all aspects of the profile comprehensively:
    - Age: {user_data['age']} - Younger clients can take more risk.
    - Marital status and dependents: {user_data['marital_status']}, {user_data['dependents']} dependents - More dependents may require conservative approach.
    - Annual income: ₹{user_data['annual_income']}, Net worth: ₹{user_data['net_worth']}, Debts: ₹{user_data['debts']}, Monthly expenses: ₹{user_data['monthly_expenses']}, Emergency fund: ₹{user_data['emergency_fund']} - Assess liquidity and ability to invest.
    - Investment amount: ₹{user_data['investment_amount']}, Horizon: approximately {user_data['investment_horizon']} years - Short horizon favors debt funds, long favors equity.
    - Financial goal: {user_data['financial_goal']}, Target amount: ₹{user_data['target_goal_amount']} - Match funds to goal, e.g., equity for growth goals like retirement.
    - Investment experience: {user_data['investment_experience']} - Novices need simpler funds.
    - Risk response: {user_data['risk_response']} (1=low tolerance, 5=high), Risk tolerance: {user_data['risk_tolerance']} - Select categories accordingly (e.g., large cap for low, mid/small for high).
    - Upcoming expenses: {user_data['upcoming_expenses']} - Ensure liquidity.
    - Existing investments: {user_data['existing_investments']} - Suggest diversification.
    - Additional info: {user_data['additional_info']}

    Fetch 15-20 top funds matching the criteria, e.g., filter using LIKE on scheme_name for fund types (large cap, mid cap, etc.).
    Sort by relevant returns based on horizon (e.g., return_5y_pct_cagr for long term).
    Include where clauses for minimum returns if appropriate.
    Ensure the query is executable and returns all columns.
    Output only the SQL query, wrapped in ```sql ... ```.
    """

    try:
        sql_model = genai.GenerativeModel(model_name)
        sql_resp = sql_model.generate_content(schema_prompt)
        sql_query = extract_sql_from_response(sql_resp.text.strip())
        logger.info(f"Generated SQL: {sql_query}")

        try:
            results = run_query(sql_query)
            logger.info(f"Retrieved {len(results)} funds")
            if not results:
                logger.warning("No funds found, using fallback query")
                fallback_sql = """
                    SELECT * FROM mutual_funds_master 
                    WHERE scheme_name LIKE '%Large Cap%' OR scheme_name LIKE '%Mid Cap%' OR scheme_name LIKE '%Flexicap%'
                    ORDER BY return_5y_pct_cagr DESC 
                    LIMIT 20
                """
                results = run_query(fallback_sql)
                logger.info(f"Fallback retrieved {len(results)} funds")
        except Exception as e:
            logger.error(f"Database query error: {e}")
            return json.dumps({"error": f"Database query error: {str(e)}", "sql": sql_query})

        current_date = date.today().isoformat()  # Convert date to string here
        analysis_prompt = f"""
        You are an expert Indian financial advisor with comprehensive knowledge of mutual funds, market cycles, macroeconomic indicators, and predictive analysis.
        Use data from AMFI-sourced mutual funds in Postgres.

        User profile (in Indian Rupees where applicable):
        {json.dumps(user_data, indent=2)}

        Mutual fund query results:
        {json.dumps(results)}

        CRITICAL INSTRUCTIONS FOR PORTFOLIO SELECTION:
        1. Select 3-6 funds MAXIMUM - this provides optimal diversification without overcomplication
        2. Choose funds that complement each other (different categories, risk levels, investment styles)
        3. Total allocation percentages must sum to exactly 100%
        4. Provide SPECIFIC, DETAILED reasons for each fund selection
        5. Consider the user's exact financial situation, goals, and risk tolerance
        6. Use historical data and current economic context to predict which fund categories will perform best in the next 1-3 years
        7. Avoid generic advice - be precise and data-driven
        8. Ensure tax efficiency in recommendations
        9. Suggest a balanced portfolio that aligns with the user's long-term financial health
        10. Equity funds should be prioritized for long-term goals like retirement, while debt funds can be included for short-term stability if needed
        11. Avoid suggesting too many funds from the same category (e.g., all large cap) - diversify across categories
        12. If the user has a low risk tolerance, favor large cap and balanced funds; for high risk tolerance, include mid cap, small cap and flexicap funds
        13. If the user has upcoming expenses, ensure sufficient liquidity by including some debt or balanced funds
        14. Always consider the user's existing investments to avoid over-concentration in any sector or category
        15. Use the latest economic data (as of {current_date}) to inform your predictions and recommendations
        16. When predicting fund performance, consider global economic factors, domestic policy changes, and sectoral growth trends
        17. Provide a clear portfolio strategy explaining how the chosen funds work together to achieve the user's goals
        18. Include notes on mutual fund taxation in India relevant to the user's profile
        19. The annual income should be considered as post-tax income for more accurate advice and the investment amount should be considered as a monthly SIP amount.
        20. Ensure the advice is actionable and easy to understand for the user
        21. ensure that the total allocation percentage sums to exactly 100%
        22. ensure that the user profile is considered in detail, including age, dependents, income, net worth, debts, expenses, emergency fund, investment horizon, financial goals, risk tolerance, upcoming expenses, and existing investments.
        23. ensure that the mutual fund data is used effectively to select the best funds for the user's profile.
        24. ensure that the economic analysis is comprehensive, covering market cycles, macroeconomic factors, and current economic scenario.
        25. ensure that the recommendations are personalized and tailored to the user's specific needs and circumstances.
        26. ensure that the user has enough emergency funds and liquidity before recommending high-risk investments.
        27. ensure that the recommendations are diversified across different fund categories and risk levels.
        28. Do not recommend more than 2 funds from the same category (e.g., large cap, mid cap, etc.).
        29. Make the recommendations easy to understand, avoiding jargon and complex financial terms.
        30. Make the recommendations personalized and actionable, providing clear next steps for the user.
        31. Instead of repeatedly mentioning "based on the user's profile", use varied phrasing to maintain engagement.
        32. Instead of repeating the user's name say you or yours to make it more engaging.
        33. Avoid using phrases like "considering the user's risk tolerance" multiple times; vary the language to keep it interesting.
        34. Instead of saying "the user's investment horizon", use phrases like "your time frame" or "the duration you plan to invest".
        35. Avoid generic statements like "mutual funds are subject to market risks"; be specific about the risks associated with the recommended funds.
        36. Instead of saying "the user's financial goals", use phrases like "your objectives" or "what you aim to achieve financially".
        37. Avoid overloading the user with too much information; focus on the most relevant details for their situation.
        38. Use a friendly and conversational tone to make the advice more relatable and less formal.
        39. If you mention any statistics or data points, ensure they are accurate and relevant to the current economic context.
        40. If you need to reference historical performance, use specific figures and time frames to provide context.
        41. If you suggest any changes to the portfolio in the future, explain why and how it aligns with changing market conditions or personal circumstances.
        42. If you feel that the user needs to save more or adjust their investment amount, provide clear reasons and suggestions on how to do so.
        43. If you recommend any specific fund, provide detailed reasons why it stands out compared to others in the same category.
        44. If you suggest a balanced or hybrid fund, explain how it provides a mix of equity and debt to suit the user's needs.
        45. If you recommend a debt fund, clarify its role in providing stability and income, especially for short-term goals.
        46. If you suggest an equity fund, highlight its growth potential and suitability for long-term wealth creation.
        47. If you mention tax implications, be specific about how they affect the user's returns based on their income and investment horizon.
        48. If you discuss market cycles, provide examples of how different fund categories have performed in past cycles.
        49. If you reference macroeconomic factors, explain how they impact mutual fund performance and the user's portfolio.
        50. If you talk about the current economic scenario, provide insights into how it might influence future fund performance.
        51. Avoid using overly technical language; aim for clarity and simplicity in your explanations.
        52. Ensure that the total allocation percentage sums to exactly 100%.
        53. Ensure that the recommendations are diversified across different fund categories and risk levels.
        54. Ensure that the user has enough emergency funds and liquidity before recommending high-risk investments.
        55. It would be good to have a friendly and conversational tone to make the advice more relatable and less formal.
        56. It would be good to provide clear next steps for the user to take after receiving the recommendations.
        57. It would be good to avoid jargon and complex financial terms to make the advice easy to understand.
        58. It would be good to focus on the most relevant details for the user's situation to avoid overwhelming them with information.
        59. It would be good to have a pie chart or bar graph to visually represent the portfolio allocation.
        60. It would be good to provide a summary of the overall portfolio strategy and why it's suitable for the user. 
        61. If you are recommending a largceap fund, compare its returns to a midcap or flexicap fund to show why it's a better choice for the user's profile.
        62. Compare the largecap fund's returns with an index fund or ETF. If the largecap fund has consistently outperformed the index, highlight this as a key reason for its selection else go or passive largecaps funds.
        61. Output MUST be valid JSON format only, no other text. Do not wrap the JSON in markdown code blocks.
        62. Use the latest economic data (as of {current_date}) to inform your predictions and recommendations.
        63. Use historical data and current economic context to predict which fund categories will perform best in the next 1-3 years.
        64. Use varied phrasing to maintain engagement and avoid repetition.
        65. Use specific figures and time frames to provide context when referencing historical performance.
        66. Use a friendly and conversational tone to make the advice more relatable and less formal.
        67. Use clear and simple language to ensure the advice is easy to understand.
        68. Use a pie chart or bar graph to visually represent the portfolio allocation.
        69. Use clear next steps for the user to take after receiving the recommendations.
        70. Use a summary of the overall portfolio strategy and why it's suitable for the user.
        71. Do not recommend more than 2 funds from the same category (e.g., large cap, mid cap, etc.).
        72. Do not use overly technical language; aim for clarity and simplicity in your explanations.
        73. Feel free to recommend index funds or ETFs if they are suitable for the user's profile.
        74. Suggest increasing the investment amount if it is too low to meet the user's financial goals based on their salary and expenses.
        75. Feel free to recommend a mix of active and passive funds to balance cost and performance.
        76. Suggest a review of the portfolio every 6-12 months to ensure it remains aligned with the user's goals and market conditions.
        77. Provide a comparison of the recommended funds with similar funds in the market to highlight their strengths.
        78. Feel free to recommend cash or liquid funds if the user has a low risk tolerance or upcoming expenses.
        79. Suggest a gradual increase in equity allocation if the user is new to investing and has a long investment horizon.
        80. If the user has a high risk tolerance and a long investment horizon, feel free to recommend a higher allocation to mid cap and small cap funds.

        Provide sound, personalized advice by comprehensively analyzing:
        - Market cycles: Use historical Nifty 50 returns year to year (e.g., 2015: -4.06%, 2016: 3.01%, 2017: 28.64%, 2018: 3.16%, 2019: 12.02%, 2020: 14.90%, 2021: 24.12%, 2022: 4.33%, 2023: 20.03%, 2024: 8.80%).
        Identify patterns: In bull markets (e.g., 2017, 2021, 2023 with >20% returns), mid and small cap funds often outperform large caps by 10-20%. In bear markets (e.g., 2015 negative), large caps lose less. In sideways (e.g., 2016, 2018 low single digits), hybrid or debt funds perform better. Relate to user's horizon and risk.
        - Macroeconomic factors: Track interest rates (current RBI repo rate: 5.50% - moderate, low rates favor equities as borrowing cheap, high rates favor debt funds), GDP growth (2024: 9.20%, 2025 forecast: 6.30% - slowing growth may favor defensive large cap funds), inflation (July 2025: 1.55% - low, positive for markets as purchasing power preserved). Analyze how fund categories performed: E.g., in high GDP growth periods, cyclical sectors in mid caps excel; in high interest rate environments, short-duration debt funds better.
        - Current economic scenario: As of {current_date} (e.g., Nifty at ~24,870), with low inflation, stable rates, moderating GDP growth, assess global factors like US tariffs, commodity prices. Predict fund performance: In this environment, if growth stabilizes, mid cap funds may outperform; if slowdown, shift to large caps. Use historical analogies for predictions.

        Tailor recommendations to user's profile, goal, risk, ensuring diversification, tax efficiency.

        For EACH recommended fund, provide SPECIFIC reasons including:
        - Why this particular fund over others in the same category
        - How it matches the user's risk profile and investment horizon
        - Historical performance metrics that make it stand out
        - How it contributes to portfolio diversification
        - Any unique features or advantages

        Output strictly in JSON with keys:
        - summary: Brief overview of the overall portfolio strategy and why it's suitable (string).
        - recommendations: List of 3-6 dicts {{"scheme_name": str, "scheme_code": str, "reason": str (DETAILED explanation with specific metrics and rationale), "allocation_percentage": float (suggested % of investment_amount)}}.
        - portfolio_strategy: Explanation of why this specific combination of funds was chosen and how they work together (string).
        - tax_notes: Notes on mutual fund taxation in India (e.g., equity >1y LTCG 12.5% above 1.25L, debt as per slab) (string).
        - predictions: Detailed prediction on which funds/categories will perform best in next 1-3 years and why, based on current scenario (string).

        REMEMBER: Total allocation must sum to exactly 100%. Choose 3-6 funds maximum for optimal diversification.
        Output MUST be valid JSON format only. Do not wrap the JSON in markdown code blocks.
        """

        analysis_model = genai.GenerativeModel(model_name)
        resp = analysis_model.generate_content(analysis_prompt)
        logger.info(f"AI response: {resp.text[:200]}...")
        return resp.text
    except Exception as e:
        logger.error(f"AI processing error: {e}")
        return json.dumps({"error": f"AI processing error: {str(e)}"})

# Flask Routes
@app.route('/')
def index():
    return render_template('form.html')

@app.route('/submit', methods=['POST'])
def submit():
    try:
        form_data = request.form
        user_data = {
            "full_name": form_data.get('full_name', ''),
            "age": form_data.get('age', '0'),
            "marital_status": form_data.get('marital_status', ''),
            "dependents": form_data.get('dependents', '0'),
            "annual_income": form_data.get('annual_income', '0'),
            "net_worth": form_data.get('net_worth', '0'),
            "debts": form_data.get('debts', '0'),
            "monthly_expenses": form_data.get('monthly_expenses', '0'),
            "emergency_fund": form_data.get('emergency_fund', '0'),
            "investment_amount": form_data.get('investment_amount', '0'),
            "investment_horizon": form_data.get('investment_horizon', ''),
            "financial_goal": form_data.get('financial_goal', ''),
            "target_goal_amount": form_data.get('target_goal_amount', '0'),
            "investment_experience": form_data.get('investment_experience', ''),
            "risk_response": form_data.get('risk_response', ''),
            "risk_tolerance": form_data.get('risk_tolerance', ''),
            "upcoming_expenses": form_data.get('upcoming_expenses', ''),
            "existing_investments": form_data.get('existing_investments', ''),
            "additional_info": form_data.get('additional_info', '')
        }

        logger.info(f"Processing form for: {user_data['full_name']}")
        
        # Save user data to PostgreSQL database
        client_id = save_client_profile(user_data)
        logger.info(f"Client data saved with ID: {client_id}")
        
        # Generate recommendations using Gemini AI
        recommendations = ask_gemini(user_data)

        if isinstance(recommendations, dict):
            advice_data = recommendations
        else:
            try:
                json_str = extract_json_from_response(recommendations)
                advice_data = json.loads(json_str)
                logger.debug(f"Parsed advice_data: {json.dumps(advice_data, indent=2)}")
            except json.JSONDecodeError as e:
                logger.error(f"JSON parsing error: {e}")
                advice_data = {
                    "summary": "We've generated recommendations, but there was an issue formatting them. Please contact support.",
                    "recommendations": [],
                    "portfolio_strategy": "Unable to generate strategy due to formatting issues.",
                    "tax_notes": "Consult a tax advisor for personalized tax advice.",
                    "predictions": "Market predictions unavailable due to technical issues."
                }

        if "error" in advice_data:
            logger.error(f"Error in recommendations: {advice_data['error']}")
            return render_template("error.html", error_message=advice_data["error"]), 500

        return render_template('results.html', client=user_data, advice=advice_data)

    except Exception as e:
        logger.error(f"Server error: {str(e)}")
        return render_template("error.html", error_message=f"Server error: {str(e)}"), 500

if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)