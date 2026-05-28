from neo4j import GraphDatabase
import psycopg2
from psycopg2.extras import DictCursor
from datetime import datetime
from config import NEO4J, POSTGRES

def ensure_constraints(session):
    """Create uniqueness constraints in Neo4j (only once)."""
    constraints = [
        "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE",
        "CREATE CONSTRAINT obs_id IF NOT EXISTS FOR (o:Observation) REQUIRE o.id IS UNIQUE",
        "CREATE CONSTRAINT vital_id IF NOT EXISTS FOR (v:Vital) REQUIRE v.id IS UNIQUE",
        "CREATE CONSTRAINT activity_id IF NOT EXISTS FOR (a:Activity) REQUIRE a.id IS UNIQUE",
        "CREATE CONSTRAINT face_id IF NOT EXISTS FOR (f:Face) REQUIRE f.id IS UNIQUE",
        "CREATE CONSTRAINT voice_id IF NOT EXISTS FOR (vo:Voice) REQUIRE vo.id IS UNIQUE",
        "CREATE CONSTRAINT music_id IF NOT EXISTS FOR (m:Music) REQUIRE m.id IS UNIQUE",
        "CREATE CONSTRAINT emotion_id IF NOT EXISTS FOR (fe:Emotion) REQUIRE fe.id IS UNIQUE"
    ]
    for c in constraints:
        session.run(c)

def build_kg():
    conn = psycopg2.connect(**POSTGRES)
    cur = conn.cursor(cursor_factory=DictCursor)

    driver = GraphDatabase.driver(NEO4J["uri"], auth=(NEO4J["user"], NEO4J["password"]))
    with driver.session() as session:
        # Ensure uniqueness constraints exist
        ensure_constraints(session)

        # Create a single User node (parameterize if multi-user)
        session.run("MERGE (u:User {id: $id})", id="user123")

        # Find the latest observation timestamp to do incremental load
        result = session.run("MATCH (o:Observation) RETURN max(o.timestamp) AS last_ts").single()
        last_ts = result["last_ts"]

    if last_ts:
        cur.execute("""
            SELECT
                fp.id as obs_id,
                fp.timestamp as obs_timestamp,
                fp.face_emotion, fp.voice_emotion, fp.vital_state, fp.activity_mood, fp.music_emotion, fp.fused_emotion,
                vs.heart_rate, vs.spo2, vs.body_temp, vs.respiration_rate as vs_respiration_rate,
                am.steps, am.sleep, am.activity, am.heart_rate as am_heart_rate, am.heart_rate_variability,
                am.skin_temperature, am.respiration_rate as am_respiration_rate, am.eda, am.sleep_stage_light,
                am.sleep_stage_deep, am.sleep_stage_rem, am.sleep_efficiency, am.sleep_awakenings, am.location_indoor_outdoor,
                fe.bounding_box as face_bbox, fe.landmarks_2d as face_landmarks, fe.confidence_score as face_confidence,
                vo.pitch_mean, vo.energy_mean, vo.speech_rate,
                mu.genre as music_genre, mu.music_emotion_tag as music_emotion
            FROM fused_predictions fp
            LEFT JOIN vital_signals vs ON vs.timestamp = fp.timestamp
            LEFT JOIN activity_mood_tracker am ON am.timestamp = fp.timestamp
            LEFT JOIN face_emotions fe ON fe.timestamp = fp.timestamp
            LEFT JOIN voice_emotion_analysis vo ON vo.timestamp = fp.timestamp
            LEFT JOIN music_plays mu ON mu.timestamp = fp.timestamp
            WHERE fp.timestamp > %s
            ORDER BY fp.timestamp;
        """, (last_ts,))
    else:
        # First run: fetch all history
        cur.execute("""
            SELECT
                fp.id as obs_id,
                fp.timestamp as obs_timestamp,
                fp.face_emotion, fp.voice_emotion, fp.vital_state, fp.activity_mood, fp.music_emotion, fp.fused_emotion,
                vs.heart_rate, vs.spo2, vs.body_temp, vs.respiration_rate as vs_respiration_rate,
                am.steps, am.sleep, am.activity, am.heart_rate as am_heart_rate, am.heart_rate_variability,
                am.skin_temperature, am.respiration_rate as am_respiration_rate, am.eda, am.sleep_stage_light,
                am.sleep_stage_deep, am.sleep_stage_rem, am.sleep_efficiency, am.sleep_awakenings, am.location_indoor_outdoor,
                fe.bounding_box as face_bbox, fe.landmarks_2d as face_landmarks, fe.confidence_score as face_confidence,
                vo.pitch_mean, vo.energy_mean, vo.speech_rate,
                mu.genre as music_genre, mu.music_emotion_tag as music_emotion
            FROM fused_predictions fp
            LEFT JOIN vital_signals vs ON vs.timestamp = fp.timestamp
            LEFT JOIN activity_mood_tracker am ON am.timestamp = fp.timestamp
            LEFT JOIN face_emotions fe ON fe.timestamp = fp.timestamp
            LEFT JOIN voice_emotion_analysis vo ON vo.timestamp = fp.timestamp
            LEFT JOIN music_plays mu ON mu.timestamp = fp.timestamp
            ORDER BY fp.timestamp;
        """)

    records = cur.fetchall()

    with driver.session() as session:
        # Create / update nodes for each record
        for r in records:
            obs_id = r["obs_id"]
            obs_ts = r["obs_timestamp"]
            obs_ts_iso = obs_ts.isoformat() if isinstance(obs_ts, datetime) else str(obs_ts)

            session.run("""
                MERGE (o:Observation {id: $obs_id})
                SET o.timestamp = $timestamp
            """, obs_id=obs_id, timestamp=obs_ts_iso)

            session.run("""
                MATCH (u:User {id: $user_id}), (o:Observation {id: $obs_id})
                MERGE (u)-[:HAS_OBSERVATION]->(o)
            """, user_id="user123", obs_id=obs_id)

            if r["vital_state"]:
                session.run("""
                    MERGE (v:Vital {id: $obs_id})
                    SET v.state = $state,
                        v.heart_rate = $hr, v.spo2 = $spo2, v.body_temp = $body_temp, v.respiration_rate = $resp_rate
                    WITH v
                    MATCH (o:Observation {id: $obs_id})
                    MERGE (o)-[:HAS_VITAL]->(v)
                """, obs_id=obs_id, state=r["vital_state"], hr=r["heart_rate"], spo2=r["spo2"],
                    body_temp=r["body_temp"], resp_rate=r["vs_respiration_rate"])

            if r["activity_mood"]:
                session.run("""
                    MERGE (a:Activity {id: $obs_id})
                    SET a.mood = $mood,
                        a.steps = $steps, a.sleep = $sleep, a.activity = $activity,
                        a.heart_rate = $hr, a.heart_rate_variability = $hrv, a.skin_temperature = $skin_temp,
                        a.respiration_rate = $resp_rate, a.eda = $eda,
                        a.sleep_stage_light = $sleep_light, a.sleep_stage_deep = $sleep_deep, a.sleep_stage_rem = $sleep_rem,
                        a.sleep_efficiency = $sleep_efficiency, a.sleep_awakenings = $sleep_awakenings, a.location = $location
                    WITH a
                    MATCH (o:Observation {id: $obs_id})
                    MERGE (o)-[:HAS_ACTIVITY]->(a)
                """, obs_id=obs_id, mood=r["activity_mood"], steps=r["steps"], sleep=r["sleep"], activity=r["activity"],
                    hr=r["am_heart_rate"], hrv=r["heart_rate_variability"], skin_temp=r["skin_temperature"],
                    resp_rate=r["am_respiration_rate"], eda=r["eda"], sleep_light=r["sleep_stage_light"],
                    sleep_deep=r["sleep_stage_deep"], sleep_rem=r["sleep_stage_rem"],
                    sleep_efficiency=r["sleep_efficiency"], sleep_awakenings=r["sleep_awakenings"],
                    location=r["location_indoor_outdoor"])

            if r["face_emotion"]:
                session.run("""
                    MERGE (f:Face {id: $obs_id})
                    SET f.state = $state,
                        f.bounding_box = $bbox, f.landmarks = $landmarks, f.confidence = $confidence
                    WITH f
                    MATCH (o:Observation {id: $obs_id})
                    MERGE (o)-[:HAS_FACE]->(f)
                """, obs_id=obs_id, state=r["face_emotion"], bbox=str(r.get("face_bbox", {})),
                    landmarks=str(r.get("face_landmarks", {})), confidence=r.get("face_confidence"))

            if r["voice_emotion"]:
                session.run("""
                    MERGE (vo:Voice {id: $obs_id})
                    SET vo.state = $state,
                        vo.pitch = $pitch, vo.energy = $energy, vo.speech_rate = $speech_rate
                    WITH vo
                    MATCH (o:Observation {id: $obs_id})
                    MERGE (o)-[:HAS_VOICE]->(vo)
                """, obs_id=obs_id, state=r["voice_emotion"], pitch=r.get("pitch_mean"),
                    energy=r.get("energy_mean"), speech_rate=r.get("speech_rate"))

            if r["music_emotion"]:
                session.run("""
                    MERGE (m:Music {id: $obs_id})
                    SET m.state = $state, m.genre = $genre
                    WITH m
                    MATCH (o:Observation {id: $obs_id})
                    MERGE (o)-[:HAS_MUSIC]->(m)
                """, obs_id=obs_id, genre=r.get("music_genre"), state=r["music_emotion"])

            if r["fused_emotion"]:
                session.run("""
                    MERGE (fe:Emotion {id: $obs_id})
                    SET fe.state = $state
                    WITH fe
                    MATCH (o:Observation {id: $obs_id})
                    MERGE (o)-[:FUSED_EMOTION]->(fe)
                """, obs_id=obs_id, state=r["fused_emotion"])

        # ✅ Create temporal edges only between consecutive observations
        session.run("""
            MATCH (o:Observation)
            WITH o ORDER BY o.timestamp
            WITH collect(o) AS obs
            UNWIND range(0, size(obs)-2) AS i
            WITH obs[i] AS o1, obs[i+1] AS o2
            MERGE (o1)-[:NEXT_OBSERVATION]->(o2)
        """)

    cur.close()
    conn.close()
    driver.close()

    print("Knowledge graph built incrementally with temporal edges.")

if __name__ == "__main__":
    build_kg()
