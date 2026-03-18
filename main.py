import os
import re
import json
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi
from google import genai
from google.genai import types
import dotenv 

# 載入 .env 檔案
dotenv.load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class GenerateRequest(BaseModel):
    video_url: str

def extract_video_id(url: str) -> str:
    regex = r"(?:v=|\/|be\/|embed\/)([0-9A-Za-z_-]{11})"
    match = re.search(regex, url)
    return match.group(1) if match else ""

@app.get("/")
async def root():
    return {"message": "後端伺服器已啟動，請使用前端網頁操作。"}

@app.post("/api/generate")
async def generate_quiz(req: GenerateRequest):
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") 
    
    if not GEMINI_API_KEY:
        print("❌ Error: 找不到 API Key!") 
        raise HTTPException(status_code=500, detail="後端 API Key 配置缺失，請檢查 .env 檔案")

    video_id = extract_video_id(req.video_url)
    if not video_id:
        raise HTTPException(status_code=400, detail="無法解析 YouTube 影片 ID，請檢查網址格式")

    # ==========================================
    # 1. 獲取字幕 (使用最新版 fetch 語法)
    # ==========================================
    try:
        print(f"🔍 準備抓取影片 ID: {video_id} 的字幕...")
        
        # 最新版本寫法：先建立物件，再呼叫 fetch
        ytt_api = YouTubeTranscriptApi()
        data = ytt_api.fetch(
            video_id, 
            languages=['zh-TW', 'zh-Hant', 'zh-Hans', 'zh', 'en']
        )
        
        full_text = " ".join([item.text for item in data])
        print(f"✅ 字幕擷取成功，總字數：{len(full_text)}")

    except Exception as e:
        print(f"❌ 字幕獲取失敗原因: {str(e)}")
        raise HTTPException(status_code=400, detail=f"該影片可能沒有提供您指定的語言字幕，或不允許抓取。錯誤細節: {str(e)}")

    # ==========================================
    # 2. 呼叫 Gemini AI 生成題目
    # ==========================================
    try:
        print("🤖 正在呼叫 Gemini AI 生成題目...")
        client = genai.Client(api_key=GEMINI_API_KEY)
        
        prompt = f"""
        你是一位專業教師。請根據以下影片字幕內容，出 5 道 4 選 1 的選擇題。
        請以繁體中文撰寫，並確保題目具備教育意義。
        
        字幕內容：
        {full_text}
        """

        response = client.models.generate_content(
            model='gemini-2.5-flash', 
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type='application/json',
                response_schema={
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "optionA": {"type": "string"},
                            "optionB": {"type": "string"},
                            "optionC": {"type": "string"},
                            "optionD": {"type": "string"},
                            "answer": {"type": "string", "enum": ["A", "B", "C", "D"]},
                            "explanation": {"type": "string"}
                        },
                        "required": ["question", "optionA", "optionB", "optionC", "optionD", "answer", "explanation"]
                    }
                }
            )
        )

        result = json.loads(response.text)
        print("✅ AI 題目生成完畢！")
        return {"success": True, "questions": result}

    except Exception as e:
        print(f"❌ AI 生成報錯細節: {str(e)}") 
        raise HTTPException(status_code=500, detail=f"AI 出題失敗: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080)