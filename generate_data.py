import psycopg2
import random
from datetime import datetime, timedelta
from psycopg2.extras import Json
from config import POSTGRES

FACE_EMOTIONS = ["happy", "sad", "angry", "neutral", "surprised"]
VOICE_EMOTIONS = ["happy", "sad", "angry", "calm", "fearful"]
MUSIC_EMOTIONS = ["energetic", "relaxing", "sad", "happy"]
ACTIVITY_MOODS = ["active", "lazy", "stressed", "relaxed"]
VITAL_STATES = ["normal", "stressed", "fatigued"]

def generate_face_data(cur, ts, i):
    face_emotion = random.choice(FACE_EMOTIONS)
    cur.execute("""
    INSERT INTO face_emotions (
        frame_id, timestamp, bounding_box, confidence_score, aligned_face_image,
        landmarks_2d, action_units, predicted_emotion, emotion_confidence
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        i, ts, Json({"x":10,"y":20,"w":100,"h":100}), round(random.uniform(0.7,1.0),2),
        "face_img_path", Json({"points":[1,2,3]}), Json({"AU01":0.3,"AU12":0.8}),
        face_emotion, round(random.uniform(0.7,1.0),2)
    ))
    return face_emotion

def generate_voice_data(cur, ts):
    mfcc = [random.uniform(0,1) for _ in range(13)]
    chroma = [random.uniform(0,1) for _ in range(12)]
    formants = [random.uniform(0,1) for _ in range(5)]
    voice_emotion = random.choice(VOICE_EMOTIONS)
    cur.execute("""
    INSERT INTO voice_emotion_analysis (
       timestamp, sample_rate, frame_size_ms, frame_stride_ms, duration_sec,
       pitch_mean, pitch_std, energy_mean, energy_std, speech_rate,
       mfcc_vector, chroma_vector, spectral_centroid, spectral_bandwidth,
       spectral_rolloff, zero_crossing_rate, formants, jitter, shimmer,
       harmonics_to_noise_ratio, predicted_emotion, emotion_confidence
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
       ts, 16000, 25.0, 10.0, 3.0,
       random.uniform(100,200), random.uniform(0,5), random.uniform(0,1), random.uniform(0,1), random.uniform(1,10),
       mfcc, chroma, random.uniform(1000,5000), random.uniform(10,1000), random.uniform(500,4000),
       random.uniform(0,1), formants, random.uniform(0,0.02), random.uniform(0,0.02), random.uniform(0,0.03),
       voice_emotion, round(random.uniform(0.7,1.0),2)
    ))
    return voice_emotion

def generate_vital_data(cur, ts):
    vital_state = random.choice(VITAL_STATES)
    cur.execute("""
    INSERT INTO vital_signals (
        timestamp, heart_rate, spo2, body_temp, respiration_rate, steps_today, predicted_state
    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
    """, (
        ts, random.randint(60,100), random.uniform(95,100),
        round(random.uniform(36.0,37.5),1), random.randint(12,20), random.randint(1000,15000),
        vital_state
    ))
    return vital_state

def generate_activity_data(cur, ts):
    steps = random.randint(0,15000)
    sleep = round(random.uniform(3,9), 2)
    activity = round(random.uniform(0,1),4)
    heart_rate = round(random.uniform(50,150),2)
    heart_rate_var = round(random.uniform(10,100),2)
    skin_temp = round(random.uniform(33,38),2)
    respiration_rate = round(random.uniform(10,25),2)
    eda = round(random.uniform(0,5),3)
    sleep_stage_light = round(random.uniform(0,300),2)
    sleep_stage_deep = round(random.uniform(0,200),2)
    sleep_stage_rem = round(random.uniform(0,150),2)
    sleep_efficiency = round(random.uniform(0,100),2)
    sleep_awakenings = random.randint(0,10)
    location = random.choice(['indoor','outdoor'])
    activity_mood = random.choice(ACTIVITY_MOODS)

    cur.execute("""
    INSERT INTO activity_mood_tracker (
        timestamp, steps, sleep, activity, heart_rate, heart_rate_variability,
        skin_temperature, respiration_rate, eda, sleep_stage_light,
        sleep_stage_deep, sleep_stage_rem, sleep_efficiency, sleep_awakenings,
        location_indoor_outdoor, activity_mood
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        ts, steps, sleep, activity, heart_rate, heart_rate_var,
        skin_temp, respiration_rate, eda, sleep_stage_light,
        sleep_stage_deep, sleep_stage_rem, sleep_efficiency, sleep_awakenings,
        location, activity_mood
    ))
    return activity_mood

def generate_music_data(cur, ts, i):
    music_emotion = random.choice(MUSIC_EMOTIONS)
    cur.execute("""
    INSERT INTO music_plays (
        timestamp, music_title, genre, music_emotion_tag, duration_played,
        user_response_emotion, interaction_type
    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
    """, (
        ts, f"Song {i}", random.choice(["pop","rock","classical","jazz"]),
        music_emotion, random.uniform(30,300),
        random.choice(FACE_EMOTIONS), random.choice(["skip","listen","like"])
    ))
    return music_emotion

def insert_synthetic_data(n=500):
    conn = psycopg2.connect(**POSTGRES)
    cur = conn.cursor()
    now = datetime.now()
    for i in range(n):
        ts = now - timedelta(minutes=n-i)
        generate_face_data(cur, ts, i)
        generate_voice_data(cur, ts)
        generate_vital_data(cur, ts)
        generate_activity_data(cur, ts)
        generate_music_data(cur, ts, i)
    conn.commit()
    cur.close()
    conn.close()
    print(f"✅ Inserted {n} synthetic samples across all modality tables.")

if __name__ == "__main__":
    insert_synthetic_data()
