# "gpt-4o-mini"
# gpt-6-luna, reasoning_effort = None
CHAT_MODEL = "gpt-6-luna"
CHAT_SETTINGS = {"model": CHAT_MODEL, "reasoning_effort": "none"}

# Hiding the Pydantic warning. 
import warnings
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")