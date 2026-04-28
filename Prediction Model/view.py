import psycopg2

# Database configuration exactly matching your setup file
DB_CONFIG = {
    "user": "postgres",
    "password": "123321",
    "host": "localhost",
    "port": "5432",
    "database": "postgres"
}

def view_all_tables():
    """Connect to the database and print all records from the created tables."""
    try:
        # Connect to PostgreSQL
        print("\n[INFO] Connecting to database...")
        conn = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()
        
        # The tables created in your database_create.py script
        tables = ["news", "prediction_response", "model_predictions"]
        
        for table in tables:
            print(f"\n" + "=" * 80)
            print(f"🗂️  CONTENTS OF TABLE: {table.upper()}")
            print("=" * 80)
            
            # Select everything from the table
            cursor.execute(f"SELECT * FROM {table}")
            rows = cursor.fetchall()
            
            # Fetch column names dynamically to make the output easier to read
            column_names = [desc[0] for desc in cursor.description]
            print(f"COLUMNS: {column_names}\n")
            
            if not rows:
                print("  -> Table is currently empty.")
            else:
                for row in rows:
                    print(f"  {row}")

        # Clean up and close connection
        cursor.close()
        conn.close()
        print("\n[SUCCESS] Data retrieval complete. Connection closed.")

    except Exception as e:
        print(f"\n❌ ERROR: {e}")

if __name__ == "__main__":
    view_all_tables()