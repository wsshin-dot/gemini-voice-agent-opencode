from fastmcp import FastMCP
from pyngrok import ngrok
import os

# Set ngrok authtoken
ngrok.set_auth_token("38baANfDkqZNrVvJkY9yaDa7QqK_2i5Z4dQ5oGatbe4zMkjM8")

# Initialize FastMCP server
mcp = FastMCP("ngrok-server")

@mcp.tool()
def connect(port: int = 8000, proto: str = "http") -> str:
    """
    Start a ngrok tunnel to the specified port.
    Returns the public URL.
    """
    try:
        # Check if 8000 is passed as a string and convert
        if isinstance(port, str) and port.isdigit():
             port = int(port)
        
        url = ngrok.connect(port, proto).public_url
        return f"Successfully started tunnel: {url}"
    except Exception as e:
        return f"Error starting tunnel: {str(e)}"

@mcp.tool()
def disconnect(public_url: str):
    """
    Disconnect a specific ngrok tunnel by its public URL.
    """
    try:
        ngrok.disconnect(public_url)
        return f"Disconnected tunnel: {public_url}"
    except Exception as e:
        return f"Error disconnecting: {str(e)}"

@mcp.tool()
def list_tunnels() -> str:
    """
    List all active ngrok tunnels.
    """
    try:
        tunnels = ngrok.get_tunnels()
        if not tunnels:
            return "No active tunnels."
        return "\n".join([t.public_url for t in tunnels])
    except Exception as e:
        return f"Error listing tunnels: {str(e)}"

if __name__ == "__main__":
    mcp.run()
