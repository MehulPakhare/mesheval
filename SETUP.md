# MeshEval: Step-by-step setup in VS Code

Follow these steps in order. If something fails, stop at that step and read the "If something goes wrong" note under it.

## What you are building

Two services that talk to each other:

1. **Backend** (FastAPI on port 8000): receives a conversation trace, asks Gemini and Groq to judge it, returns a merged report.
2. **Frontend** (Streamlit on port 8501): lets you paste a trace and see the report visually.

You will run two terminals at the same time. One for each service.

---

## Step 0: Install the prerequisites (one-time)

You need four things installed on your machine. Check each one before moving on.

### 0.1 Python 3.10 or newer

Open a terminal and run:

```
python --version
```

If it says 3.10 or higher, skip to 0.2. If it says 3.9 or lower, or "command not found", install from [python.org/downloads](https://www.python.org/downloads/). On Windows, **tick the "Add Python to PATH" checkbox** in the installer.

### 0.2 Git

```
git --version
```

If missing, install from [git-scm.com/downloads](https://git-scm.com/downloads).

### 0.3 VS Code

Install from [code.visualstudio.com](https://code.visualstudio.com/).

### 0.4 VS Code extensions

Open VS Code. Click the Extensions icon in the left sidebar (looks like four squares). Install these two:

- **Python** by Microsoft
- **Pylance** by Microsoft (usually auto-installed with Python)

---

## Step 1: Get the project into VS Code

### 1.1 Extract the zip

Unzip the `mesheval.zip` file I gave you. You will get a folder called `mesheval`.

### 1.2 Open it in VS Code

In VS Code: **File → Open Folder → select the `mesheval` folder**.

The left panel should show:

```
mesheval/
  backend/
  frontend/
  sample_traces/
  README.md
  ...
```

### 1.3 Open the built-in terminal

**View → Terminal** (or press `` Ctrl+` `` on Windows/Linux, `` Cmd+` `` on Mac).

A terminal opens at the bottom, already in the `mesheval` folder. Good.

---

## Step 2: Get your two free API keys

You need one key from Google and one from Groq. Both are free.

### 2.1 Gemini API key

1. Go to [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2. Sign in with a Google account
3. Click **Create API key**
4. Copy the key somewhere temporary (a scratch file)

### 2.2 Groq API key

1. Go to [console.groq.com/keys](https://console.groq.com/keys)
2. Sign in (GitHub or email)
3. Click **Create API Key**, give it a name like "mesheval", copy the key

### 2.3 Put them in the backend .env file

In VS Code's file explorer (left panel), look inside the `backend` folder. You will see `.env.example`.

1. Right-click `.env.example` → **Copy**
2. Right-click in the `backend` folder → **Paste**
3. Rename the copy to `.env` (just `.env`, no extension)
4. Open `.env` and replace the placeholder values with your real keys:

```
GEMINI_API_KEY=AIzaSy...your_real_key
GROQ_API_KEY=gsk_...your_real_key
```

5. Save the file (`Ctrl+S` / `Cmd+S`).

**If something goes wrong:** If VS Code hides the `.env` file because it starts with a dot, check the View menu and make sure hidden files are shown. On macOS Finder, press `Cmd+Shift+.` to toggle hidden files.

---

## Step 3: Set up the backend

### 3.1 Move into the backend folder

In the VS Code terminal:

```
cd backend
```

### 3.2 Create a virtual environment

A virtual environment is an isolated Python setup just for this project, so installing packages here does not touch your system Python.

```
python -m venv .venv
```

This creates a `.venv` folder inside `backend/`. It takes about 10 seconds. Nothing visible happens except the prompt returns.

### 3.3 Activate the virtual environment

This is the step that trips everyone up. The command is different depending on your OS and shell.

**Mac / Linux:**
```
source .venv/bin/activate
```

**Windows PowerShell (the default VS Code terminal on Windows):**
```
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt (cmd.exe):**
```
.venv\Scripts\activate.bat
```

If it worked, your terminal prompt now starts with `(.venv)`.

**If something goes wrong on Windows PowerShell:** You may see a red error about execution policies. Run this once, then retry activation:
```
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 3.4 Install the backend dependencies

With the virtual environment active:

```
pip install -r requirements.txt
```

This takes 30 to 60 seconds. You will see a lot of green "Successfully installed..." output. Warnings are fine. A red "ERROR" is not.

### 3.5 Run the backend

```
uvicorn main:app --reload
```

You should see something like:

```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Started reloader process
INFO:     Application startup complete.
```

Leave this terminal alone. Do not close it. The backend is now running.

### 3.6 Quick smoke test

Open a browser and go to [http://localhost:8000/health](http://localhost:8000/health). You should see:

```json
{"status":"ok"}
```

Also try [http://localhost:8000/docs](http://localhost:8000/docs). This is FastAPI's auto-generated API playground. You can test the `/evaluate` endpoint from here if you want.

---

## Step 4: Set up the frontend

### 4.1 Open a second terminal

In VS Code, click the **+** icon at the top of the terminal panel to open a new terminal. **Do not close the backend terminal.** You now have two terminals.

### 4.2 In the new terminal, go to the frontend folder

```
cd frontend
```

### 4.3 Create and activate a separate virtual environment for the frontend

```
python -m venv .venv
```

Then activate it (same commands as 3.3, just in this new terminal):

- Mac/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

### 4.4 Install frontend dependencies

```
pip install -r requirements.txt
```

### 4.5 Run the frontend

```
streamlit run app.py
```

Streamlit will automatically open your browser to [http://localhost:8501](http://localhost:8501). If it does not, open that URL manually.

---

## Step 5: Run your first eval

On the MeshEval page in your browser:

1. In the sidebar, open the "Pick a sample" dropdown. You should see four samples: `clean_baseline`, `handoff_loss_refund`, `premature_closure_billing`, `task_drift_booking`.
2. Pick `handoff_loss_refund`.
3. Click **Load sample**.
4. The user intent and trace fill in on the left side.
5. Click **Run eval**.
6. After 3 to 8 seconds (two LLM calls in series), you should see a report on the right with at least one high-confidence `handoff_loss` flag on turn 2.

Try the other three samples to see the full range.

---

## Step 6: Understanding what you built

Open `backend/evaluator.py` in VS Code. This is the core of the project. Read it top to bottom once. The important parts:

- `JUDGE_SYSTEM_PROMPT` defines the three failure modes. This is the opinionated part. You could add more failure modes here.
- `JudgeClient` wraps both LLMs behind one interface.
- `evaluate_trace` runs both judges, merges their flags by `(failure_type, turn_index)`, and computes agreement.

Open `backend/main.py`. This is just the HTTP layer. FastAPI handles validation via the Pydantic models.

Open `frontend/app.py`. This is the visualization. If you want to change what the UI looks like, this is the only file to touch.

---

## Step 7: Stopping and restarting later

**To stop** everything: in each terminal, press `Ctrl+C`. Close the browser tab.

**To restart** later: open VS Code on the `mesheval` folder, open two terminals, and in each:

Terminal 1:
```
cd backend
source .venv/bin/activate    (or .venv\Scripts\Activate.ps1 on Windows)
uvicorn main:app --reload
```

Terminal 2:
```
cd frontend
source .venv/bin/activate
streamlit run app.py
```

You do not need to reinstall anything or remake the venvs. They persist.

---

## Step 8: Common problems and fixes

**"uvicorn: command not found"** - You did not activate the venv, or you are in the wrong terminal. Check your prompt starts with `(.venv)`.

**"GEMINI_API_KEY is not set"** - Your `.env` file is missing, in the wrong folder, or has a typo. It must be at `backend/.env`. Open it and check there are no extra spaces around the `=` sign.

**"Cannot reach backend"** in the Streamlit sidebar - The backend is not running. Check terminal 1.

**Eval hangs for more than 30 seconds** - One of the LLM APIs is slow or rate-limited. Look at terminal 1 for errors. Groq is usually very fast (under 2 seconds). If Gemini free tier is rate-limited, wait a minute and retry.

**JSON parse errors in the report** - Rare, but if a judge ignored the JSON format instruction, the trace gets counted as "no failures." Rerun. If it happens often, lower the temperature in `evaluator.py` (already at 0.1 for Groq; add `temperature=0.1` to the Gemini config if needed).

**"ModuleNotFoundError: No module named 'fastapi'"** - You did not activate the venv before running `uvicorn`. Activate it and retry.

---

## Step 9: Pushing to GitHub (for the portfolio)

Once it works locally:

```
cd ..          (back to the mesheval folder)
git init
git add .
git commit -m "initial commit"
```

Create a new empty repo on GitHub, then:

```
git remote add origin https://github.com/YOUR_USERNAME/mesheval.git
git branch -M main
git push -u origin main
```

The `.gitignore` already excludes `.env` and `.venv/`, so your API keys will not be pushed.

For the demo video and LinkedIn post, use the exact text from the main README or from my previous message. Record a 30 to 60 second screen recording of loading `handoff_loss_refund`, clicking Run, and showing the red card appear. That is your portfolio piece.
