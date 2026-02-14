# create_tables.py
import psycopg2

# Connect to database
connection = psycopg2.connect(
    host="localhost",
    database="advisor_ai",
    user="postgres",
    password="kolkata",
    port="2000"
)
cursor = connection.cursor()

# 1. Client Profiles table - MODIFIED to include all form fields
cursor.execute("""
    CREATE TABLE IF NOT EXISTS client_profiles (
        client_id SERIAL PRIMARY KEY,
        full_name VARCHAR(100) NOT NULL,
        age INTEGER NOT NULL,
        marital_status VARCHAR(20),
        dependents INTEGER,
        salary_income NUMERIC(12,2),           -- maps from 'annual_income'
        net_worth NUMERIC(12,2),               -- maps from 'net_worth'
        debts NUMERIC(12,2),                   -- maps from 'debts'
        monthly_expenses NUMERIC(12,2),        -- maps from 'monthly_expenses'
        emergency_fund NUMERIC(12,2),          -- maps from 'emergency_fund'
        investment_assets NUMERIC(12,2),       -- maps from 'investment_amount'
        time_horizon VARCHAR(20),              -- maps from 'investment_horizon'
        financial_goal VARCHAR(50),            -- maps from 'financial_goal'
        target_goal_amount NUMERIC(12,2),      -- maps from 'target_goal_amount'
        investment_experience VARCHAR(50),     -- maps from 'investment_experience'
        reaction_to_loss VARCHAR(50),          -- maps from 'risk_response'
        risk_tolerance VARCHAR(50),            -- maps from 'risk_tolerance'
        upcoming_expenses TEXT,                -- maps from 'upcoming_expenses'
        existing_investments TEXT,             -- maps from 'existing_investments'
        additional_info TEXT,                  -- maps from 'additional_info'
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
""")

# 2. Mutual Funds Master table (unchanged)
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

connection.commit()
cursor.close()
connection.close()
print("Tables client_profiles and mutual_funds_master created successfully!")