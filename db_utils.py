import psycopg2
from psycopg2.extras import execute_values
from config import POSTGRES

def get_connection():
    return psycopg2.connect(**POSTGRES)

def create_tables():
    conn = get_connection()
    cur = conn.cursor()

    # FACE EMOTION
    cur.execute("""
        CREATE TABLE IF NOT EXISTS face_emotions (
            id SERIAL PRIMARY KEY,
            frame_id BIGINT NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            bounding_box JSONB NOT NULL,
            confidence_score FLOAT NOT NULL,
            aligned_face_image TEXT,
            landmarks_2d JSONB,
            action_units JSONB,
            predicted_emotion VARCHAR(20) NOT NULL,
            emotion_confidence FLOAT NOT NULL
        );
    """)

    # VOICE EMOTION
    cur.execute("""
        CREATE TABLE IF NOT EXISTS voice_emotion_analysis (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            sample_rate INT NOT NULL,
            frame_size_ms FLOAT NOT NULL,
            frame_stride_ms FLOAT NOT NULL,
            duration_sec FLOAT NOT NULL,
            pitch_mean FLOAT,
            pitch_std FLOAT,
            energy_mean FLOAT,
            energy_std FLOAT,
            speech_rate FLOAT,
            mfcc_vector FLOAT[],
            chroma_vector FLOAT[],
            spectral_centroid FLOAT,
            spectral_bandwidth FLOAT,
            spectral_rolloff FLOAT,
            zero_crossing_rate FLOAT,
            formants FLOAT[],
            jitter FLOAT,
            shimmer FLOAT,
            harmonics_to_noise_ratio FLOAT,
            predicted_emotion VARCHAR(50),
            emotion_confidence FLOAT
        );
    """)

    # VITAL SIGNS
    cur.execute("""
        CREATE TABLE IF NOT EXISTS vital_signals (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            heart_rate INT,
            spo2 FLOAT,
            body_temp FLOAT,
            respiration_rate INT,
            steps_today INT,
            predicted_state VARCHAR(20)
        );
    """)

    # ACTIVITY-MOOD TRACKER
    cur.execute("""
        CREATE TABLE IF NOT EXISTS activity_mood_tracker (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            steps INT,
            sleep FLOAT,
            activity FLOAT,
            heart_rate FLOAT,
            heart_rate_variability FLOAT,
            skin_temperature FLOAT,
            respiration_rate FLOAT,
            eda FLOAT,
            sleep_stage_light FLOAT,
            sleep_stage_deep FLOAT,
            sleep_stage_rem FLOAT,
            sleep_efficiency FLOAT,
            sleep_awakenings INT,
            location_indoor_outdoor TEXT,
            activity_mood VARCHAR(20)  -- ✅ added
        );
    """)

    # BACKGROUND MUSIC
    cur.execute("""
        CREATE TABLE IF NOT EXISTS music_plays (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            music_title TEXT,
            genre VARCHAR(50),
            music_emotion_tag VARCHAR(50),
            duration_played FLOAT,
            user_response_emotion VARCHAR(50),
            interaction_type VARCHAR(50)
        );
    """)

    # FUSION TABLE
    cur.execute("""
        CREATE TABLE IF NOT EXISTS fused_predictions (
            id SERIAL PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            face_emotion TEXT,
            voice_emotion TEXT,
            vital_state TEXT,
            activity_mood TEXT,
            music_emotion TEXT,
            fused_emotion TEXT,
            face_features JSONB,
            voice_features JSONB,
            vital_features JSONB,
            activity_features JSONB,
            music_features JSONB
        );
    """)

    conn.commit()
    cur.close()
    conn.close()

def insert_data(table, rows, columns):
    conn = get_connection()
    cur = conn.cursor()
    query = f"INSERT INTO {table} ({','.join(columns)}) VALUES %s"
    execute_values(cur, query, rows)
    conn.commit()
    cur.close()
    conn.close()
