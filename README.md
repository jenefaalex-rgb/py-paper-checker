Execution Steps
Open your terminal in the directory where you saved these files.

Install the requirements:

Bash
pip install -r requirements.txt
Set your Anthropic API key. (Do not hardcode it into the script).

Linux/Mac: export ANTHROPIC_API_KEY="your-key-here"

Windows (Command Prompt): set ANTHROPIC_API_KEY="your-key-here"

Windows (PowerShell): $env:ANTHROPIC_API_KEY="your-key-here"

Run the app:

Bash
streamlit run app.py
