import psycopg2
from psycopg2 import sql
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

print("=" * 80)
print("🗄️  FAKE NEWS DETECTOR - DATABASE SETUP")
print("=" * 80)

# Database configuration
DB_CONFIG = {
    "user": "postgres",
    "password": "123321",
    "host": "localhost",
    "port": "5432"
}

def create_database():
    """Create the database if it doesn't exist"""
    try:
        # Connect to default postgres database
        print("\n[INFO] Connecting to PostgreSQL...")
        conn = psycopg2.connect(
            database="postgres",
            user=DB_CONFIG["user"],
            password=DB_CONFIG["password"],
            host=DB_CONFIG["host"],
            port=DB_CONFIG["port"]
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = conn.cursor()
        
        # Check if database exists
        cursor.execute("SELECT 1 FROM pg_database WHERE datname='postgres'")
        exists = cursor.fetchone()
        
        if exists:
            print("[INFO] Database 'postgres' already exists!")
        else:
            cursor.execute("CREATE DATABASE postgres")
            print("[SUCCESS] Database 'postgres' created!")
        
        cursor.close()
        conn.close()
        
    except Exception as e:
        print(f"[ERROR] Database creation: {e}")

def create_tables():
    """Create all necessary tables for the Fake News Detector project"""
    
    try:
        # Connect to PostgreSQL
        print("\n[INFO] Connecting to database 'postgres'...")
        conn = psycopg2.connect(
            database="postgres",
            user=DB_CONFIG["user"],
            password=DB_CONFIG["password"],
            host=DB_CONFIG["host"],
            port=DB_CONFIG["port"]
        )
        cursor = conn.cursor()
        cursor.execute('SET search_path TO public')
        
        print("[SUCCESS] Connected to database!")
        
        # Drop existing tables (optional - careful with this!)
        print("\n[INFO] Dropping existing tables (if any)...")
        cursor.execute("""
            DROP TABLE IF EXISTS model_predictions CASCADE;
            DROP TABLE IF EXISTS prediction_response CASCADE;
            DROP TABLE IF EXISTS news CASCADE;
        """)
        conn.commit()
        print("[SUCCESS] Old tables dropped!")
        
        # Create NEWS table
        print("\n[INFO] Creating 'news' table...")
        cursor.execute("""
            CREATE TABLE news (
                id SERIAL PRIMARY KEY,
                text TEXT NOT NULL,
                source_url VARCHAR(500),
                status VARCHAR(20) DEFAULT 'pending',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Add indexes for news table
        cursor.execute("CREATE INDEX idx_news_status ON news(status)")
        cursor.execute("CREATE INDEX idx_news_created_at ON news(created_at DESC)")
        conn.commit()
        print("[SUCCESS] 'news' table created with indexes!")
        
        # Create PREDICTION_RESPONSE table
        print("\n[INFO] Creating 'prediction_response' table...")
        cursor.execute("""
            CREATE TABLE prediction_response (
                id SERIAL PRIMARY KEY,
                news_id BIGINT NOT NULL,
                prediction VARCHAR(10) NOT NULL,
                confidence DOUBLE PRECISION NOT NULL,
                explanation TEXT,
                top_features TEXT,
                analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_news
                    FOREIGN KEY(news_id) 
                    REFERENCES news(id)
                    ON DELETE CASCADE
            )
        """)
        
        # Add index for prediction_response
        cursor.execute("CREATE INDEX idx_prediction_news_id ON prediction_response(news_id)")
        conn.commit()
        print("[SUCCESS] 'prediction_response' table created with indexes!")
        
        # Create MODEL_PREDICTIONS table
        print("\n[INFO] Creating 'model_predictions' table...")
        cursor.execute("""
            CREATE TABLE model_predictions (
                id SERIAL PRIMARY KEY,
                news_id BIGINT NOT NULL,
                model_name VARCHAR(50) NOT NULL,
                prediction VARCHAR(10) NOT NULL,
                confidence DOUBLE PRECISION NOT NULL,
                analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_news_model
                    FOREIGN KEY(news_id) 
                    REFERENCES news(id)
                    ON DELETE CASCADE
            )
        """)
        
        # Add indexes for model_predictions
        cursor.execute("CREATE INDEX idx_model_predictions_news_id ON model_predictions(news_id)")
        cursor.execute("CREATE INDEX idx_model_predictions_model_name ON model_predictions(model_name)")
        conn.commit()
        print("[SUCCESS] 'model_predictions' table created with indexes!")
        
        # Verify tables
        print("\n" + "=" * 80)
        print("VERIFICATION")
        print("=" * 80)
        
        cursor.execute("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public' 
              AND table_type = 'BASE TABLE'
            ORDER BY table_name
        """)
        
        tables = cursor.fetchall()
        print("\n[INFO] Tables created:")
        for table in tables:
            print(f"  ✓ {table[0]}")
        
        # Test insert (optional)
        print("\n[INFO] Testing with sample data...")
        cursor.execute("""
            INSERT INTO news (text, source_url, status) 
            VALUES ('Test article for verification', 'https://example.com', 'pending')
            RETURNING id
        """)
        test_id = cursor.fetchone()[0]
        
        cursor.execute("""
            INSERT INTO prediction_response (news_id, prediction, confidence, explanation)
            VALUES (%s, 'Fake', 0.95, 'Test explanation')
        """, (test_id,))
        
        cursor.execute("""
            INSERT INTO model_predictions (news_id, model_name, prediction, confidence)
            VALUES 
                (%s, 'Random Forest', 'Fake', 0.95),
                (%s, 'LSTM', 'Fake', 0.98)
        """, (test_id, test_id))
        
        conn.commit()
        
        # Verify test data
        cursor.execute("SELECT COUNT(*) FROM news")
        news_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM prediction_response")
        pred_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM model_predictions")
        model_count = cursor.fetchone()[0]
        
        print(f"  ✓ News records: {news_count}")
        print(f"  ✓ Prediction responses: {pred_count}")
        print(f"  ✓ Model predictions: {model_count}")
        
        # Clean up test data
        cursor.execute("DELETE FROM news WHERE id = %s", (test_id,))
        conn.commit()
        print("\n[INFO] Test data cleaned up!")
        
        # Close connection
        cursor.close()
        conn.close()
        
        print("\n" + "=" * 80)
        print("✅ DATABASE SETUP COMPLETE!")
        print("=" * 80)
        print("\nDatabase: postgres")
        print("Username: postgres")
        print("Password: 123321")
        print("\nAll tables created successfully!")
        print("You can now run the application.")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        
        if conn:
            conn.rollback()
            conn.close()

if __name__ == "__main__":
    print("\n⚠️  WARNING: This will DROP existing tables!")
    response = input("Continue? (yes/no): ")
    
    if response.lower() in ['yes', 'y']:
        create_database()
        create_tables()
    else:
        print("\n[CANCELLED] Database setup cancelled.")