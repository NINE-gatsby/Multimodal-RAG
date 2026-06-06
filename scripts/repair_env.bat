@echo off
setlocal
cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
)

echo Removing packages that conflict with the project's RAGAS/LangChain 0.3 stack...
".venv\Scripts\python.exe" -m pip uninstall -y langchain-classic langgraph langgraph-prebuilt langgraph-sdk

echo Installing the project dependency set...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo Checking installed versions...
".venv\Scripts\python.exe" -m pip check
".venv\Scripts\python.exe" -c "import ragas, langchain, langchain_community, langchain_openai; print('ragas', ragas.__version__); print('langchain', langchain.__version__); print('langchain-community', langchain_community.__version__); print('langchain-openai ok')"

echo Done.
