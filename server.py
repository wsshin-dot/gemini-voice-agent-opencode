import asyncio
import os
import json
import traceback
import subprocess
from fastapi import FastAPI, WebSocket, Request, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    print("Error: GOOGLE_API_KEY not found in .env file.")
    exit(1)

# Configuration
MODEL_ID = "models/gemini-2.0-flash-exp"  # Optimized for Real-time Audio
HOST = "0.0.0.0"
PORT = 8000

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Initialize Gemini Client
client = genai.Client(api_key=API_KEY, http_options={"api_version": "v1alpha"})


# Tool Definition
def run_command(command: str) -> str:
    """
    Executes a shell command on the user's PC (Windows) within the OpenCode environment.
    Use this to list files, run scripts, git operations, or check system status.
    """
    print(f"\n[Tool] Executing: {command}")
    try:
        # 윈도우 환경에 맞춰 shell=True 사용
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=30
        )
        output = result.stdout
        if result.stderr:
            output += f"\nSTDERR: {result.stderr}"
        if not output.strip():
            output = "Command executed successfully (no output)."

        # Truncate output if too long to prevent context overflow
        if len(output) > 1000:
            output = output[:1000] + "... (output truncated)"

        print(f"[Tool Output] {output[:100]}...")
        return output
    except Exception as e:
        return f"Error: {str(e)}"


tools_config = [run_command]


@app.get("/", response_class=HTMLResponse)
async def get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket Connected")

    # Audio Queue for sending to Gemini
    gemini_audio_queue = asyncio.Queue()

    # Config for Gemini Session
    config = {
        "response_modalities": ["AUDIO"],
        "tools": tools_config,
        "system_instruction": (
            "You are OpenCode Voice Assistant. You are running on the user's Windows PC. "
            "Your goal is to help the user control this computer and the OpenCode environment via voice commands. "
            "You can execute shell commands using the `run_command` tool. "
            "Always confirm what you are doing before or while executing commands. "
            "Keep your audio responses concise and direct, suitable for a real-time voice conversation."
        ),
    }

    try:
        async with client.aio.live.connect(model=MODEL_ID, config=config) as session:
            print(f"Connected to Gemini: {MODEL_ID}")

            # Task: Receive audio from Phone -> Send to Gemini
            async def receive_from_phone():
                try:
                    while True:
                        data = await websocket.receive_bytes()
                        # Assuming the phone sends raw PCM or we handle the blob.
                        # For simplicity, let's assume the frontend sends PCM16
                        # properly encoded, or we send it as a blob that Gemini understands.
                        # Gemini Live API accepts PCM 16bit 16kHz or 24kHz.
                        await session.send(
                            {"data": data, "mime_type": "audio/pcm"}, end_of_turn=False
                        )
                except WebSocketDisconnect:
                    print("Client disconnected")
                    raise
                except Exception as e:
                    print(f"Error receiving from phone: {e}")

            # Task: Receive from Gemini -> Send to Phone
            async def receive_from_gemini():
                async for message in session.receive():
                    # Handle Audio Response
                    if message.server_content and message.server_content.model_turn:
                        for part in message.server_content.model_turn.parts:
                            if part.inline_data:
                                # Send audio back to phone
                                # We send binary data directly
                                await websocket.send_bytes(part.inline_data.data)

                    # Handle Tool Calls
                    if message.tool_call:
                        for tool_call in message.tool_call.function_calls:
                            if tool_call.name == "run_command":
                                cmd = tool_call.args.get("command")
                                if cmd:
                                    result = await asyncio.to_thread(run_command, cmd)

                                    # Send Response back to Gemini
                                    tool_response = types.LiveClientToolResponse(
                                        function_responses=[
                                            types.FunctionResponse(
                                                name="run_command",
                                                id=tool_call.id,
                                                response={"result": result},
                                            )
                                        ]
                                    )
                                    await session.send(input=tool_response)
                                    print(f"[Tool Response Sent]")

            # Run tasks concurrently
            receive_task = asyncio.create_task(receive_from_phone())
            gemini_task = asyncio.create_task(receive_from_gemini())

            # Wait for disconnection
            done, pending = await asyncio.wait(
                [receive_task, gemini_task],
                return_when=asyncio.FIRST_COMPLETED,
            )

            for task in pending:
                task.cancel()

    except Exception as e:
        print(f"Session Error: {e}")
        traceback.print_exc()
    finally:
        await websocket.close()


if __name__ == "__main__":
    import uvicorn
    from pyngrok import ngrok

    # Open a ngrok tunnel to the localhost on port 8000
    # Note: If you have a free account, this will generate a random URL each time
    try:
        public_url = ngrok.connect(str(PORT)).public_url
        print(f"\n[ngrok] Public URL: {public_url}")
        print(f"[ngrok] Open this URL on your mobile phone to connect.\n")
    except Exception as e:
        print(f"[ngrok] Error: {e}")
        print(
            "Make sure you have authenticated ngrok with: ngrok config add-authtoken <token>"
        )

    # 0.0.0.0 is crucial for mobile access
    uvicorn.run(app, host=HOST, port=PORT)
