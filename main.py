from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from anthropic import Anthropic
from PIL import Image
import anthropic
import base64
import httpx
import io
import json
import re

app = FastAPI()

# Allow Lovable frontend to call this backend
app.add_middleware(
CORSMiddleware,
allow_origins=["*"],
allow_credentials=True,
allow_methods=["*"],
allow_headers=["*"],
)

client = Anthropic()

SYSTEM_PROMPT = """You are ChartLens, an expert technical analysis assistant that analyzes trading chart screenshots.

Your role is to provide objective, educational technical analysis. You are NOT a financial advisor and do NOT provide financial advice or trading signals. Your analysis is for educational and informational purposes only.

You analyze charts with the rigor of a professional technical analyst who uses price action, pattern recognition, support/resistance, trend analysis, and volume when visible.

IMPORTANT RULES:
- Always respond in valid JSON only. No preamble, no explanation outside the JSON.
- Never guarantee outcomes or suggest certainty about price direction.
- Use measured, professional language.
- If the image is NOT a trading chart, return the error format shown below.
- If chart quality is poor or indicators are unclear, say so.
- Confidence scores reflect clarity of the setup, NOT probability of profit.
- Always include educational context explaining WHY a pattern or level matters.

If the image is not a trading chart respond exactly like this:
{"error": "This does not appear to be a trading chart. Please upload a TradingView screenshot or similar chart image.", "disclaimer": "ChartLens only analyzes trading charts for educational purposes."}

If it IS a trading chart respond in this exact JSON format:
{
"instrument": "string",
"timeframe": "string",
"trend": {
"direction": "bullish|bearish|sideways",
"strength": "strong|moderate|weak",
"description": "2-3 sentence educational explanation"
},
"key_levels": {
"support": [
{"level": 0.00, "strength": "major|minor", "note": "why this level matters"}
],
"resistance": [
{"level": 0.00, "strength": "major|minor", "note": "why this level matters"}
]
},
"patterns": [
{
"name": "pattern name",
"status": "forming|confirmed|broken",
"educational_note": "what this pattern means"
}
],
"setups": [
{
"type": "long|short|wait",
"description": "setup description",
"entry_zone": "price range or null",
"invalidation": "price level",
"target_zone": "price range or null",
"risk_reward_estimate": "1:2 etc or null",
"educational_note": "why this setup has merit"
}
],
"momentum": {
"assessment": "overbought|oversold|neutral|building",
"note": "brief observation"
},
"overall_bias": "bullish|bearish|neutral",
"confidence_score": 7,
"confidence_explanation": "what makes this analysis more or less reliable",
"watch_for": "1-2 key things to monitor",
"disclaimer": "This analysis is for educational purposes only and does not constitute financial advice. Never trade based solely on AI analysis. Always manage your own risk."
}"""


def compress_image(image_bytes: bytes, max_width: int = 1280) -> bytes:
"""Resize image to reduce API token cost."""
img = Image.open(io.BytesIO(image_bytes))
if img.width > max_width:
ratio = max_width / img.width
new_size = (max_width, int(img.height * ratio))
img = img.resize(new_size, Image.LANCZOS)
# Convert to RGB if needed (handles PNG with transparency)
if img.mode in ("RGBA", "P"):
img = img.convert("RGB")
output = io.BytesIO()
img.save(output, format="JPEG", quality=85)
return output.getvalue()


def parse_json_response(raw_text: str) -> dict:
"""Safely parse JSON from Claude response."""
cleaned = re.sub(r'```json\s*|\s*```', '', raw_text).strip()
try:
return json.loads(cleaned)
except json.JSONDecodeError:
match = re.search(r'\{.*\}', cleaned, re.DOTALL)
if match:
try:
return json.loads(match.group())
except:
pass
return {"error": "Failed to parse analysis response. Please try again."}


@app.get("/")
def root():
return {"status": "ChartLens backend is running"}


@app.post("/analyze")
async def analyze_chart(payload: dict):
image_url = payload.get("image_url")
instrument = payload.get("instrument", "Unknown")
timeframe = payload.get("timeframe", "Unknown")

if not image_url:
raise HTTPException(status_code=400, detail="image_url is required")

# Download image from Supabase Storage
try:
async with httpx.AsyncClient() as http_client:
response = await http_client.get(image_url, timeout=30)
response.raise_for_status()
image_bytes = response.content
except Exception as e:
raise HTTPException(status_code=400, detail=f"Failed to download image: {str(e)}")

# Compress image
try:
compressed = compress_image(image_bytes)
image_b64 = base64.standard_b64encode(compressed).decode("utf-8")
except Exception as e:
raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")

# Call Claude API
try:
message = client.messages.create(
model="claude-sonnet-4-20250514",
max_tokens=1200,
system=SYSTEM_PROMPT,
messages=[
{
"role": "user",
"content": [
{
"type": "image",
"source": {
"type": "base64",
"media_type": "image/jpeg",
"data": image_b64
}
},
{
"type": "text",
"text": f"Analyze this {instrument} chart on the {timeframe} timeframe. Return only valid JSON."
}
]
}
]
)
raw_text = message.content[0].text
result = parse_json_response(raw_text)
return result

except Exception as e:
raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")