#!/usr/bin/env python3
"""
Setup script for AI Interview System
Automates the initial setup process
"""

import os
import subprocess
import sys

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def setup_environment():
    """Set up the development environment"""
    print("🚀 Setting up AI Interview System")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create virtual environment
    if not os.path.exists("venv"):
        if not run_command("python -m venv venv", "Creating virtual environment"):
            return False
    
    # Activate virtual environment and install dependencies
    if os.name == 'nt':  # Windows
        activate_cmd = "venv\\Scripts\\activate && "
    else:  # Unix/Linux/Mac
        activate_cmd = "source venv/bin/activate && "
    
    if not run_command(f"{activate_cmd}pip install --upgrade pip", "Upgrading pip"):
        return False
    
    if not run_command(f"{activate_cmd}pip install -r requirements.txt", "Installing dependencies"):
        return False
    
    # Create .env file if it doesn't exist
    if not os.path.exists(".env"):
        print("📝 Creating .env file...")
        with open(".env", "w") as f:
            f.write("# Hugging Face API Token\n")
            f.write("# Get your token from: https://huggingface.co/settings/tokens\n")
            f.write("HUGGINGFACE_API_TOKEN=your_token_here\n")
        print("✅ .env file created")
        print("⚠️  Please edit .env and add your Hugging Face API token")
    
    # Create necessary directories
    os.makedirs("static", exist_ok=True)
    os.makedirs("templates", exist_ok=True)
    os.makedirs("deployment", exist_ok=True)
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\n📋 Next Steps:")
    print("1. Get your Hugging Face API token:")
    print("   - Go to https://huggingface.co/settings/tokens")
    print("   - Create a new token (read access)")
    print("   - Copy the token")
    print("2. Edit the .env file and replace 'your_token_here' with your actual token")
    print("3. Run the application:")
    if os.name == 'nt':
        print("   - venv\\Scripts\\activate")
    else:
        print("   - source venv/bin/activate")
    print("   - python app.py")
    print("4. Open http://localhost:5000 in your browser")
    print("\n🧪 Optional: Test the API with 'python test_api.py'")
    
    return True

if __name__ == "__main__":
    success = setup_environment()
    if not success:
        print("\n❌ Setup failed. Please check the errors above and try again.")
        sys.exit(1)