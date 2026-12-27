CSC567 Audio Noise Reduction Application
========================================

Prerequisites:
- Python 3.10 or higher installed (with "Add Python to PATH" checked)

How to Run (Windows):
1. Extract this ZIP folder to your computer.
2. Open the extracted folder in VS Code (or Command Prompt).
3. Open a terminal inside the project folder and run:

   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   python main.py

4. Your browser will automatically open the GUI at http://127.0.0.1:7860.

How to Run (macOS / Linux):
1. Extract the ZIP folder and open Terminal inside it.
2. Run:

   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   python3 main.py

How to Test:
1. Upload the original WAV file from: assets/input/
2. Select Filter Family, Filter Type, Order, and Cutoff frequencies.
3. Click "Apply Selected Filter" (Tab 1), "Run All 4 Filter Families" (Tab 2),
   or "Run Orders 2, 4 & 6" (Tab 3).
4. Generated WAV files save to assets/output/ and plots save to plots/.