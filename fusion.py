import psycopg2
from psycopg2.extras import Json, DictCursor
from datetime import datetime, timedelta
from collections import defaultdict
from config import POSTGRES

# Configurable parameters
FUSION_WINDOW_MINUTES = 1  # Size of the sliding window (in minutes)
MODALITY_WEIGHTS = {
    "face": 1.0,
    "voice": 1.0,
    "vital": 1.0,
    "activity": 1.0,
    "music": 0.5  # Lower impact for music by default
}

def get_recent_rows(cursor, table, window_start, window_end, emotion_col, timestamp_col="timestamp"):
    cursor.execute(
        f"SELECT {timestamp_col}, {emotion_col} FROM {table} "
        f"WHERE {timestamp_col} >= %s AND {timestamp_col} <= %s",
        (window_start, window_end)
    )
    return cursor.fetchall()

def weighted_majority(emotion_lists):
    weight_counter = defaultdict(float)
    for modality, emotions in emotion_lists.items():
        for row in emotions:
            if row[1]:  # row[1] = label
                weight_counter[row[1]] += MODALITY_WEIGHTS.get(modality, 1.0)
    return max(weight_counter, key=weight_counter.get) if weight_counter else "neutral"

def fuse_predictions():
    conn = psycopg2.connect(**POSTGRES)
    cur = conn.cursor(cursor_factory=DictCursor)
    
    # Use the latest timestamp across all modalities instead of fused_predictions
    cur.execute("""
        SELECT GREATEST(
            COALESCE((SELECT MAX(timestamp) FROM face_emotions), '-infinity'),
            COALESCE((SELECT MAX(timestamp) FROM voice_emotion_analysis), '-infinity'),
            COALESCE((SELECT MAX(timestamp) FROM vital_signals), '-infinity'),
            COALESCE((SELECT MAX(timestamp) FROM activity_mood_tracker), '-infinity'),
            COALESCE((SELECT MAX(timestamp) FROM music_plays), '-infinity')
        )
    """)
    fusion_time = cur.fetchone()[0]
    if not fusion_time:
        print("No data available for fusion.")
        conn.close()
        return

    window_end = fusion_time
    window_start = fusion_time - timedelta(minutes=FUSION_WINDOW_MINUTES)
    
    # Query each modality in window
    face_rows = get_recent_rows(cur, "face_emotions", window_start, window_end, "predicted_emotion")
    voice_rows = get_recent_rows(cur, "voice_emotion_analysis", window_start, window_end, "predicted_emotion")
    vital_rows = get_recent_rows(cur, "vital_signals", window_start, window_end, "predicted_state")
    activity_rows = get_recent_rows(cur, "activity_mood_tracker", window_start, window_end, "activity_mood")  # ✅ fixed
    music_rows = get_recent_rows(cur, "music_plays", window_start, window_end, "music_emotion_tag")
    
    emotion_lists = {
        "face": face_rows,
        "voice": voice_rows,
        "vital": vital_rows,
        "activity": activity_rows,
        "music": music_rows
    }
    fused_emotion = weighted_majority(emotion_lists)
    
    # Fetch latest entry per modality in window
    def get_latest(table):
        cur.execute(
            f"SELECT * FROM {table} WHERE timestamp >= %s AND timestamp <= %s "
            f"ORDER BY timestamp DESC LIMIT 1",
            (window_start, window_end)
        )
        return cur.fetchone()
    
    face_row = get_latest("face_emotions")
    voice_row = get_latest("voice_emotion_analysis")
    vital_row = get_latest("vital_signals")
    activity_row = get_latest("activity_mood_tracker")
    music_row = get_latest("music_plays")
    
    # Setup feature JSONs
    face_features = Json({"emotion": face_row["predicted_emotion"]} if face_row else {})
    voice_features = Json({"emotion": voice_row["predicted_emotion"]} if voice_row else {})
    vital_features = Json({"state": vital_row["predicted_state"]} if vital_row else {})
    activity_features = Json({"mood": activity_row["activity_mood"]} if activity_row else {})  # ✅ fixed
    music_features = Json({"emotion": music_row["music_emotion_tag"]} if music_row else {})

    # Insert fused record
    cur.execute("""
        INSERT INTO fused_predictions
        (timestamp, face_emotion, voice_emotion, vital_state, activity_mood, music_emotion,
         fused_emotion, face_features, voice_features, vital_features, activity_features, music_features)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            window_end,
            face_row["predicted_emotion"] if face_row else None,
            voice_row["predicted_emotion"] if voice_row else None,
            vital_row["predicted_state"] if vital_row else None,
            activity_row["activity_mood"] if activity_row else None,  # ✅ fixed
            music_row["music_emotion_tag"] if music_row else None,
            fused_emotion,
            face_features,
            voice_features,
            vital_features,
            activity_features,
            music_features
        )
    )

    conn.commit()
    cur.close()
    conn.close()
    print(f"Window-based weighted fusion complete → {fused_emotion}")

if __name__ == "__main__":
    fuse_predictions()
