"""Settings for the robot dog. Change things here, not in the code."""

DOG_NAME = "Rover"          # used in replies and on the status topic
OWNER = "courtland"         # your first name, lower case: goes in the topics

# MQTT: the class broker. The assignment gives ws://test.mosquitto.org:8080
# (MQTT over WebSockets). If that can't connect, we fall back to plain TCP
# on 1883, which reaches the same broker and the same topics.
BROKER_HOST = "test.mosquitto.org"
BROKER_WS_PORT = 8080
BROKER_TCP_PORT = 1883
# Backup brokers Rover ALSO listens on, with the same topics: the class broker
# sometimes refuses new connections for hours. (host, websocket port, tcp port)
# Replies go out on every broker. Set to [] to use only the class broker.
BACKUP_BROKERS = [("broker.hivemq.com", 8000, 1883)]

CMD_TOPIC = f"ME193/q/{OWNER}/cmd"        # commands come in here
STATUS_TOPIC = f"ME193/q/{OWNER}/status"  # what it's doing, retained, kept fresh;
                                          # any other message posted here gets a fresh status
REPLY_TOPIC = f"ME193/q/{OWNER}"          # answers when the command doesn't name a topic

# A command like "...send back on topic fred..." names a bare topic (no "/").
# It's unclear whether that means "fred" or "ME193/q/fred", so publish to
# both. Set to "" to publish only to exactly what was named.
BARE_TOPIC_PREFIX = "ME193/q/"

# Safety limits on any plan (from the parser now, the LLM later)
MAX_STEPS = 8
MAX_PLAN_SECONDS = 75
MAX_COMMAND_CHARS = 500
MAX_QUEUED_COMMANDS = 3

# Default motion (percent of motor range; see the sketch's MIN/MAX_PWM)
DRIVE_SPEED = 60
TURN_SPEED = 70
CM_PER_SECOND = 30.0        # measured: 60 cm in 2 s at speed 60 (2026-12-07)

PETTING = True              # pat on the head -> tail wag ("!pet off" to disable)
# The brain. "llm" = the local model (falls back to "rules" if the model
# server isn't reachable); "rules" = hand-written parser only.
BRAIN = "llm"
LLM_URL = "http://llamacpp-models-runner:9999"   # Arduino's llama.cpp brick service
LLM_MODEL = "Qwen3.5-0.8B-Q4_0"                  # picked from the benchmark (docs/model_comparison.md)
LLM_TIMEOUT_S = 60

STATUS_EVERY_S = 10       # status refresh while nothing changes
LOOP_HZ = 50
