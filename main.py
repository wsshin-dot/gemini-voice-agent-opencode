import asyncio
import os
import sys
import traceback
import pyaudio
import subprocess
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    print("Error: GOOGLE_API_KEY not found in .env file.")
    print("Please create a .env file with GOOGLE_API_KEY=your_key_here")
    sys.exit(1)

# Audio Configuration
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 24000  # Gemini 2.0 Flash 001 works well with 24kHz
CHUNK_SIZE = 512

# Common configuration
MODEL_ID = "models/gemini-2.0-flash-exp"

client = genai.Client(api_key=API_KEY, http_options={"api_version": "v1alpha"})

async def audio_input_stream(pyaudio_instance, session):
    """Captures audio from microphone and sends it to the session."""
    stream = pyaudio_instance.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK_SIZE,
    )
    
    print("Microphone listening...")
    try:
        while True:
            # Run blocking read in thread
            data = await asyncio.to_thread(stream.read, CHUNK_SIZE, exception_on_overflow=False)
            if not data:
                break
            await session.send({"data": data, "mime_type": "audio/pcm"}, end_of_turn=False)
    except Exception as e:
        print(f"Audio input error: {e}")
    finally:
        stream.stop_stream()
        stream.close()

async def audio_output_stream(pyaudio_instance, audio_queue):
    """Plays audio received from the model."""
    stream = pyaudio_instance.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        output=True,
    )
    
    print("Speaker ready...")
    try:
        while True:
            audio_data = await audio_queue.get()
            if audio_data is None:
                break
            await asyncio.to_thread(stream.write, audio_data)
            audio_queue.task_done()
    except Exception as e:
        print(f"Audio output error: {e}")
    finally:
        stream.stop_stream()
        stream.close()

# Tools definitions
def run_command(command: str) -> str:
    """
    Executes a shell command on the user's PC (Windows).
    Use this tool to list files, check status, run programs, or any other terminal operation.
    """
    print(f"\n[Tool Execution] Running command: {command}")
    try:
        # Use shell=True for Windows command execution
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
        output = result.stdout
        if result.stderr:
            output += f"\nSTDERR: {result.stderr}"
        if not output.strip():
            output = "Command executed successfully with no output."
        print(f"[Tool Output] {output[:200]}..." if len(output) > 200 else f"[Tool Output] {output}")
        return output
    except Exception as e:
        print(f"[Tool Error] {e}")
        return f"Error executing command: {str(e)}"

# Define tool config for the client
tools_config = [run_command]

async def main():
    p = pyaudio.PyAudio()
    audio_queue = asyncio.Queue()

    config = {
        "response_modalities": ["AUDIO"],
        "tools": tools_config,
    }

    try:
        async with client.aio.live.connect(model=MODEL_ID, config=config) as session:
            print(f"Connected to {MODEL_ID}")
            print("Say something like 'List files in current directory'...")
            
            # Start audio I/O tasks
            input_task = asyncio.create_task(audio_input_stream(p, session))
            output_task = asyncio.create_task(audio_output_stream(p, audio_queue))

            # Receive loop
            async for message in session.receive():
                if message.server_content and message.server_content.model_turn:
                    for part in message.server_content.model_turn.parts:
                        if part.inline_data:
                            await audio_queue.put(part.inline_data.data)
                
                if message.tool_call:
                     for tool_call in message.tool_call.function_calls:
                        name = tool_call.name
                        args = tool_call.args
                        
                        # Handle tool calls
                        if name == "run_command":
                            command = args.get("command")
                            # Execute blocking command in thread
                            result = await asyncio.to_thread(run_command, command)
                            
                            # Construct and send tool response
                            tool_response = types.LiveClientToolResponse(
                                function_responses=[
                                    types.FunctionResponse(
                                        name=name,
                                        id=tool_call.id,
                                        response={"result": result}
                                    )
                                ]
                            )
                            await session.send(input=tool_response)
                            print("[Tool Response Sent]")
                            
            # Cleanup
            input_task.cancel()
            await audio_queue.put(None)
            await output_task

    except Exception as e:
        traceback.print_exc()
    finally:
        p.terminate()

if __name__ == "__main__":
    asyncio.run(main())
