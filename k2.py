"""
AI Fraud Detection System with Login
Complete Fraud Prediction App with Authentication + Admin Panel
"""

import streamlit as st
import pandas as pd
import joblib
import json
import os
import sqlite3
from datetime import datetime
import plotly.express as px

# -------------------------------
# Configuration
# -------------------------------
MODEL_FILE = "fraud_detection_pipeline.pkl"
USER_FILE = "users.json"
TRANSACTION_FILE = "transactions.json"
DB_FILE = "fraud_detection.db"

# -------------------------------
# SQLite Database Setup
# -------------------------------
def init_database():
    """Initialize SQLite database with required tables"""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL,
            role TEXT DEFAULT 'user',
            email TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create transactions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT NOT NULL,
            transaction_type TEXT NOT NULL,
            amount REAL NOT NULL,
            oldbalanceOrg REAL DEFAULT 0,
            newbalanceOrig REAL DEFAULT 0,
            oldbalanceDest REAL DEFAULT 0,
            newbalanceDest REAL DEFAULT 0,
            balanceDiffOrig REAL DEFAULT 0,
            balanceDiffDest REAL DEFAULT 0,
            result TEXT NOT NULL,
            probability REAL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user) REFERENCES users (username)
        )
    ''')
    
    conn.commit()
    conn.close()

# Initialize database on startup
init_database()

# -------------------------------
# SQLite Database Functions
# -------------------------------
def save_user_to_db(username, password, role="user", email=None):
    """Save user to SQLite database"""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT OR REPLACE INTO users (username, password, role, email, created_at)
        VALUES (?, ?, ?, ?, ?)
    ''', (username, password, role, email, datetime.now().isoformat()))
    
    conn.commit()
    conn.close()

def load_user_from_db(username):
    """Load user from SQLite database"""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT username, password, role, email, created_at FROM users WHERE username = ?
    ''', (username,))
    
    result = cursor.fetchone()
    conn.close()
    
    if result:
        return {
            "username": result[0],
            "password": result[1],
            "role": result[2],
            "email": result[3],
            "created_at": result[4]
        }
    return None

def get_all_users_from_db():
    """Get all users from SQLite database"""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT username, password, role, email, created_at FROM users ORDER BY created_at DESC
    ''')
    
    results = cursor.fetchall()
    conn.close()
    
    users = {}
    for result in results:
        users[result[0]] = {
            "password": result[1],
            "role": result[2],
            "email": result[3],
            "created_at": result[4]
        }
    return users

def delete_user_from_db(username):
    """Delete user from SQLite database"""
    if username == "admin":
        return False  # Cannot delete admin
    
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    cursor.execute('DELETE FROM users WHERE username = ?', (username,))
    cursor.execute('DELETE FROM transactions WHERE user = ?', (username,))
    
    conn.commit()
    conn.close()
    return True

def save_transaction_to_db(transaction_data):
    """Save transaction to SQLite database"""
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO transactions 
            (user, transaction_type, amount, oldbalanceOrg, newbalanceOrig, 
             oldbalanceDest, newbalanceDest, balanceDiffOrig, balanceDiffDest, 
             result, probability)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            transaction_data.get("user"),
            transaction_data.get("transaction_type"),
            transaction_data.get("amount"),
            transaction_data.get("oldbalanceOrg", 0),
            transaction_data.get("newbalanceOrig", 0),
            transaction_data.get("oldbalanceDest", 0),
            transaction_data.get("newbalanceDest", 0),
            transaction_data.get("balanceDiffOrig", 0),
            transaction_data.get("balanceDiffDest", 0),
            transaction_data.get("result"),
            transaction_data.get("probability")
        ))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        st.error(f"Error saving transaction: {e}")
        return False

def get_transactions_from_db(user=None):
    """Get transactions from SQLite database"""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    if user:
        cursor.execute('''
            SELECT * FROM transactions WHERE user = ? ORDER BY timestamp DESC
        ''', (user,))
    else:
        cursor.execute('''
            SELECT * FROM transactions ORDER BY timestamp DESC
        ''')
    
    results = cursor.fetchall()
    conn.close()
    
    transactions = []
    for result in results:
        transactions.append({
            "id": result[0],
            "user": result[1],
            "transaction_type": result[2],
            "amount": result[3],
            "oldbalanceOrg": result[4],
            "newbalanceOrig": result[5],
            "oldbalanceDest": result[6],
            "newbalanceDest": result[7],
            "balanceDiffOrig": result[8],
            "balanceDiffDest": result[9],
            "result": result[10],
            "probability": result[11],
            "timestamp": result[12]
        })
    return transactions

def get_transaction_stats_from_db():
    """Get transaction statistics from SQLite database"""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    # Total transactions
    cursor.execute('SELECT COUNT(*) FROM transactions')
    total_transactions = cursor.fetchone()[0]
    
    # Fraud transactions
    cursor.execute('SELECT COUNT(*) FROM transactions WHERE result = "FRAUD"')
    fraud_transactions = cursor.fetchone()[0]
    
    # Safe transactions
    cursor.execute('SELECT COUNT(*) FROM transactions WHERE result = "SAFE"')
    safe_transactions = cursor.fetchone()[0]
    
    # Total amount
    cursor.execute('SELECT SUM(amount) FROM transactions')
    total_amount = cursor.fetchone()[0] or 0
    
    # Fraud amount
    cursor.execute('SELECT SUM(amount) FROM transactions WHERE result = "FRAUD"')
    fraud_amount = cursor.fetchone()[0] or 0
    
    conn.close()
    
    return {
        "total_transactions": total_transactions,
        "fraud_transactions": fraud_transactions,
        "safe_transactions": safe_transactions,
        "total_amount": total_amount,
        "fraud_amount": fraud_amount
    }

# -------------------------------
# Create Files If Not Exist
# -------------------------------
if not os.path.exists(USER_FILE):
    with open(USER_FILE, "w") as f:
        json.dump({}, f)

if not os.path.exists(TRANSACTION_FILE):
    with open(TRANSACTION_FILE, "w") as f:
        json.dump([], f)

# -------------------------------
# Utility Functions
# -------------------------------
def load_users():
    with open(USER_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USER_FILE, "w") as f:
        json.dump(users, f, indent=4)

def load_transactions():
    with open(TRANSACTION_FILE, "r") as f:
        return json.load(f)

def save_transactions(transactions):
    with open(TRANSACTION_FILE, "w") as f:
        json.dump(transactions, f, indent=4)

# -------------------------------
# Create Default Admin (if empty)
# -------------------------------
# Check if admin exists in SQLite, if not create it
admin_user = load_user_from_db("admin")
if not admin_user:
    save_user_to_db("admin", "admin123", "admin", "admin@fraudguard.ai")

# Also maintain JSON for backward compatibility
users_data = load_users()
if len(users_data) == 0:
    users_data["admin"] = {
        "password": "admin123",
        "role": "admin",
        "created_at": datetime.now().isoformat()
    }
    save_users(users_data)

# -------------------------------
# Load Model
# -------------------------------
try:
    model = joblib.load(MODEL_FILE)
except:
    st.error("❌ Model file not found.")
    st.stop()

# -------------------------------
# Authentication Pages
# -------------------------------
def login_page():
    st.title("🔐 Login - Fraud Guard AI")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        # Use SQLite database only
        user_data = load_user_from_db(username)
        
        if user_data:
            # SQLite user found
            if user_data["password"] == password:
                st.session_state.logged_in = True
                st.session_state.username = username
                st.session_state.role = user_data["role"]
                st.success("✅ Login Successful")
                st.rerun()
            else:
                st.error("❌ Invalid Username or Password")
        else:
            st.error("❌ Invalid Username or Password - User not found in database")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Go to Register"):
            st.session_state.page = "register"
            st.rerun()
    with col2:
        st.write("")  # Empty space instead of button

def register_page():
    st.title("📝 Register")

    new_user = st.text_input("Create Username")
    new_pass = st.text_input("Create Password", type="password")
    email = st.text_input("Email (Optional)")

    if st.button("Register"):
        # Check SQLite first
        existing_user = load_user_from_db(new_user)
        
        if existing_user:
            st.error("⚠ Username already exists")
        else:
            # Save to SQLite
            save_user_to_db(new_user, new_pass, "user", email if email else None)
            st.success("✅ Registration Successful")
            st.session_state.page = "login"
            st.rerun()

    if st.button("Back to Login"):
        st.session_state.page = "login"
        st.rerun()

# -------------------------------
# Prediction Section
# -------------------------------
def prediction_section():
    st.subheader("💳 Transaction Prediction")

    transaction_type = st.selectbox(
        "Transaction Type",
        ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    )

    amount = st.number_input("Amount", min_value=0.0)
    oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0)
    newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0)
    oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0)
    newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0)

    if st.button("Predict"):
        balanceDiffOrig = oldbalanceOrg - newbalanceOrig
        balanceDiffDest = newbalanceDest - oldbalanceDest

        input_data = pd.DataFrame([{
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest,
            "balanceDiffOrig": balanceDiffOrig,
            "balanceDiffDest": balanceDiffDest
        }])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        result = "FRAUD" if prediction == 1 else "SAFE"

        st.metric("Fraud Probability", f"{probability*100:.2f}%")

        if result == "FRAUD":
            st.error("🚨 Fraudulent Transaction")
        else:
            st.success("✅ Safe Transaction")

        # Save to SQLite database
        transaction_data = {
            "user": st.session_state.username,
            "transaction_type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest,
            "balanceDiffOrig": balanceDiffOrig,
            "balanceDiffDest": balanceDiffDest,
            "result": result,
            "probability": round(probability, 2)
        }
        
        if save_transaction_to_db(transaction_data):
            st.success("Transaction saved successfully!")
        else:
            st.error("Failed to save transaction")

# -------------------------------
# History
# -------------------------------
def show_history():
    st.subheader("📊 Transaction History")

    # Get transactions from SQLite
    transactions = get_transactions_from_db(st.session_state.username)

    if transactions:
        df = pd.DataFrame(transactions)
        # Format timestamp
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601').dt.strftime('%Y-%m-%d %H:%M:%S')
        
        st.dataframe(df[['timestamp', 'transaction_type', 'amount', 'result', 'probability']], 
                    use_container_width=True, hide_index=True)

        summary = df["result"].value_counts().reset_index()
        summary.columns = ["Result", "Count"]

        fig = px.pie(summary, names="Result", values="Count")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No transactions yet.")

# -------------------------------
# Admin Panel
# -------------------------------
def admin_panel():
    st.title("🛠️ Admin Panel")

    menu = st.sidebar.selectbox(
        "Admin Menu",
        ["📊 System Overview", "👥 Manage Users", "💳 View All Transactions", "🚨 Fraud Analysis", "🤖 Model Info"]
    )

    if menu == "📊 System Overview":
        system_overview()
    elif menu == "👥 Manage Users":
        manage_users()
    elif menu == "💳 View All Transactions":
        view_all_transactions()
    elif menu == "🚨 Fraud Analysis":
        fraud_analysis()
    elif menu == "🤖 Model Info":
        model_info()

def system_overview():
    st.subheader("📊 System Overview")
    
    # Get data from SQLite
    users = get_all_users_from_db()
    stats = get_transaction_stats_from_db()
    transactions = get_transactions_from_db()
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Users", len(users))
    
    with col2:
        st.metric("Total Transactions", stats["total_transactions"])
    
    with col3:
        st.metric("Fraud Cases", stats["fraud_transactions"])
    
    with col4:
        fraud_rate = (stats["fraud_transactions"] / stats["total_transactions"] * 100) if stats["total_transactions"] > 0 else 0
        st.metric("Fraud Rate", f"{fraud_rate:.1f}%")
    
    # Recent Activity
    st.markdown("### 🕐 Recent Activity")
    if transactions:
        recent_df = pd.DataFrame(transactions[:5])  # Get first 5 (most recent)
        if 'timestamp' in recent_df.columns:
            recent_df['timestamp'] = pd.to_datetime(recent_df['timestamp'], format='ISO8601').dt.strftime('%Y-%m-%d %H:%M:%S')
        st.dataframe(recent_df[['timestamp', 'user', 'amount', 'result']], 
                    use_container_width=True, hide_index=True)
    else:
        st.info("No transactions yet.")

def manage_users():
    st.subheader("👥 Manage Users")
    
    users = get_all_users_from_db()
    
    if users:
        # User Statistics
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Users", len(users))
        with col2:
            admin_count = sum(1 for u in users.values() if u.get("role") == "admin")
            st.metric("Admin Users", admin_count)
        
        # User List
        st.markdown("### 👤 Registered Users")
        
        for username, user_data in users.items():
            with st.expander(f"👤 {username}"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.write(f"**Username:** {username}")
                
                with col2:
                    role = user_data.get("role", "user")
                    email = user_data.get("email", "Not provided")
                    created = user_data.get("created_at", "Unknown")[:10] if user_data.get("created_at") else "Unknown"
                    
                    st.write(f"**Role:** {role}")
                    st.write(f"**Email:** {email}")
                    st.write(f"**Created:** {created}")
                
                with col3:
                    if username != "admin":
                        if st.button("🗑️ Delete", key=f"delete_{username}"):
                            if delete_user_from_db(username):
                                st.success(f"User {username} deleted!")
                                st.rerun()
                            else:
                                st.error("Cannot delete admin user!")
                    else:
                        st.write("👑 **Admin**")
    else:
        st.info("No users registered yet.")

def view_all_transactions():
    st.subheader("💳 View All Transactions")
    
    transactions = get_transactions_from_db()
    stats = get_transaction_stats_from_db()
    
    if transactions:
        # Statistics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Amount", f"₹{stats['total_amount']:,.2f}")
        
        with col2:
            avg_amount = stats['total_amount'] / stats['total_transactions'] if stats['total_transactions'] > 0 else 0
            st.metric("Average Amount", f"₹{avg_amount:,.2f}")
        
        with col3:
            st.metric("Fraud Amount", f"₹{stats['fraud_amount']:,.2f}")
        
        # Transaction Table
        st.markdown("### 📋 All Transactions")
        
        df = pd.DataFrame(transactions)
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], format='ISO8601').dt.strftime('%Y-%m-%d %H:%M:%S')
        
        # Color coding for results
        def highlight_result(val):
            color = 'background-color: #ffcccc' if val == 'FRAUD' else 'background-color: #ccffcc'
            return f'{color}'
        
        styled_df = df.style.applymap(highlight_result, subset=['result'])
        st.dataframe(styled_df, use_container_width=True)
        
        # Export
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download All Transactions", csv,
                           "all_transactions.csv", "text/csv")
    else:
        st.info("No transactions yet.")

def fraud_analysis():
    st.subheader("🚨 Fraud Analysis")
    
    transactions = get_transactions_from_db()
    stats = get_transaction_stats_from_db()
    
    if transactions:
        df = pd.DataFrame(transactions)
        
        # Fraud Statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Fraud", stats["fraud_transactions"])
        
        with col2:
            st.metric("Total Safe", stats["safe_transactions"])
        
        with col3:
            fraud_rate = (stats["fraud_transactions"] / stats["total_transactions"] * 100) if stats["total_transactions"] > 0 else 0
            st.metric("Fraud Rate", f"{fraud_rate:.1f}%")
        
        with col4:
            st.metric("Fraud Amount", f"₹{stats['fraud_amount']:,.2f}")
        
        # Visualizations
        st.markdown("### 📊 Fraud Visualizations")
        
        # Pie Chart
        fraud_summary = df["result"].value_counts().reset_index()
        fraud_summary.columns = ["Result", "Count"]
        
        fig_pie = px.pie(fraud_summary, names="Result", values="Count",
                         title="Fraud vs Safe Transactions",
                         color_discrete_map={"FRAUD": "#ff6b6b", "SAFE": "#51cf66"})
        st.plotly_chart(fig_pie, use_container_width=True)
        
        # Transaction Type Analysis (if available)
        if 'transaction_type' in df.columns:
            st.markdown("### 💳 Fraud by Transaction Type")
            
            type_fraud = df.groupby('transaction_type')['result'].value_counts().unstack(fill_value=0)
            fig_bar = px.bar(type_fraud, title="Fraud by Transaction Type",
                           labels={"value": "Count", "transaction_type": "Transaction Type"},
                           barmode='group')
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Recent Fraud Cases
        st.markdown("### 🚨 Recent Fraud Cases")
        fraud_transactions = df[df['result'] == 'FRAUD']
        if not fraud_transactions.empty:
            recent_fraud = fraud_transactions.head(5).copy()  # Get first 5 (most recent)
            if 'timestamp' in recent_fraud.columns:
                recent_fraud['timestamp'] = pd.to_datetime(recent_fraud['timestamp'], format='ISO8601').dt.strftime('%Y-%m-%d %H:%M:%S')
            st.dataframe(recent_fraud[['timestamp', 'user', 'amount', 'transaction_type']].iloc[::-1] 
                        if 'transaction_type' in recent_fraud.columns 
                        else recent_fraud[['timestamp', 'user', 'amount']].iloc[::-1],
                        use_container_width=True, hide_index=True)
        else:
            st.info("No fraud cases detected yet.")
    else:
        st.info("No transactions available for analysis.")

def model_info():
    st.subheader("🤖 Model Information")
    
    try:
        # Load model
        model = joblib.load("fraud_detection_pipeline.pkl")
        
        # Model Details
        st.markdown("### 📋 Model Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Model Type:** Machine Learning Pipeline")
            st.write("**Algorithm:** Random Forest Classifier")
            st.write("**Features:** 8 Input Features")
            st.write("**Output:** Binary Classification")
        
        with col2:
            st.write("**Purpose:** Fraud Detection")
            st.write("**Training Data:** Financial Transactions")
            st.write("**Accuracy:** High Precision")
            st.write("**Status:** Production Ready")
        
        # Feature Information
        st.markdown("### 🔍 Feature Information")
        
        features = [
            "type - Transaction Type",
            "amount - Transaction Amount",
            "oldbalanceOrg - Sender Old Balance",
            "newbalanceOrig - Sender New Balance",
            "oldbalanceDest - Receiver Old Balance",
            "newbalanceDest - Receiver New Balance",
            "balanceDiffOrig - Sender Balance Difference",
            "balanceDiffDest - Receiver Balance Difference"
        ]
        
        for i, feature in enumerate(features, 1):
            st.write(f"{i}. {feature}")
        
        # Transaction Types Supported
        st.markdown("### 💳 Supported Transaction Types")
        
        trans_types = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
        
        col1, col2, col3 = st.columns(3)
        
        for i, trans_type in enumerate(trans_types):
            if i < 2:
                col1.write(f"• {trans_type}")
            elif i < 4:
                col2.write(f"• {trans_type}")
            else:
                col3.write(f"• {trans_type}")
        
        # Model Performance
        st.markdown("### 📈 Model Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Precision", "High")
        with col2:
            st.metric("Recall", "High")
        with col3:
            st.metric("F1-Score", "High")
        with col4:
            st.metric("Speed", "Real-time")
        
    except Exception as e:
        st.error(f"Error loading model information: {e}")

# -------------------------------
# Main App
# -------------------------------
def main():

    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if "page" not in st.session_state:
        st.session_state.page = "login"
    
    if "username" not in st.session_state:
        st.session_state.username = ""
    
    if "role" not in st.session_state:
        st.session_state.role = "user"

    if not st.session_state.logged_in:
        if st.session_state.page == "login":
            login_page()
        elif st.session_state.page == "register":
            register_page()
        else:
            login_page()
        return

    # Get user from SQLite database only
    current_user = load_user_from_db(st.session_state.username)
    if not current_user:
        st.error("❌ User not found in database")
        st.session_state.logged_in = False
        st.session_state.page = "login"
        st.rerun()
        return
    
    is_admin = current_user.get("role") == "admin"

    st.sidebar.success(f"Logged in as {st.session_state.username}")

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.page = "login"
        st.rerun()

    menu = ["🔮 Predict", "📊 History"]
    if is_admin:
        menu.append("🛠️ Admin Panel")

    choice = st.sidebar.selectbox("Menu", menu)

    if choice == "🔮 Predict":
        prediction_section()
    elif choice == "📊 History":
        show_history()
    elif choice == "🛠️ Admin Panel":
        if is_admin:
            admin_panel()
        else:
            st.error("Access Denied")

if __name__ == "__main__":
    main()
