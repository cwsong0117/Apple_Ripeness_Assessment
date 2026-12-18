# Apple Ripeness Assessment

A Streamlit application that detects apples in uploaded images or a live camera feed, classifies their ripeness, and generates an assessment report.

## Before you run the application

### 1. Install the prerequisites

Make sure you have:

- Python 3.11 (recommended)
- `pip`
- Git, if you are cloning the repository
- A webcam and browser camera permission if you want to use live detection
- An internet connection if you want to sign in with Google or use Gemini-generated report summaries

### 2. Confirm that the trained model is present

The application expects these files, one model per fruit:

```text
Model Training/svm_final_model.pkl
Model Training/svm_banana_model.pkl
```

Both are included in the repository. If it is missing, restore or download it before running the application; ripeness classification will otherwise be unavailable.

### 3. Create and activate a virtual environment

From the repository root, run the commands for your operating system.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 4. Install the dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

You do not need to install TensorFlow for the current application. The included classifier uses scikit-learn and is loaded with Joblib.

### 5. Configure optional services

The application can be explored as a guest without a user account. The following configuration is only required for the related features.

#### Google sign-in and saved analysis history

Create `.streamlit/secrets.toml` and add your Supabase project details:

```toml
[supabase]
url = "https://YOUR_PROJECT_ID.supabase.co"
key = "YOUR_SUPABASE_PUBLISHABLE_KEY"

# Set this when the URL cannot be detected correctly, especially in deployment.
# redirect_url = "http://localhost:8501/"
```

The Supabase project must have Google authentication enabled and be configured with the redirect URL used by the application. Saved history also needs the `analyses` and `analysis_results` tables and a private `apple-images` Storage bucket. To create them, with rules that let each user see only their own history, run [`supabase/setup.sql`](supabase/setup.sql) once in the Supabase SQL Editor.

On Streamlit Community Cloud, paste the same `[supabase]` section into the app's **Settings → Secrets**, with `redirect_url` set to the app's address. Then add that address followed by `**` under **Authentication → URL Configuration → Redirect URLs** in Supabase.

Do not commit `.streamlit/secrets.toml`; it is already listed in `.gitignore`.

#### Gemini-generated report summaries

Reports still work without Gemini and will use a local fallback summary. To enable Gemini-generated summaries, set `GEMINI_API_KEY` before starting Streamlit. You may also override the default model with `GEMINI_MODEL`.

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
# Optional: $env:GEMINI_MODEL = "YOUR_MODEL_NAME"
```

macOS or Linux:

```bash
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
# Optional: export GEMINI_MODEL="YOUR_MODEL_NAME"
```

#### Live camera on a remote deployment

Local camera use normally works with the built-in STUN configuration. For a deployment behind restrictive NAT or a firewall, set these environment variables using credentials from your TURN provider:

```text
TURN_URL
TURN_USERNAME
TURN_CREDENTIAL
```

## Run the application

Run this command from the repository root while the virtual environment is active:

```bash
python -m streamlit run app.py
```

Then open `http://localhost:8501` if Streamlit does not open it automatically. Choose **Explore as guest** for a setup that does not use Supabase.

## Banana model

Bananas use their own model, `Model Training/svm_banana_model.pkl`. You only need the dataset below to retrain it.

1. Download the BananaID dataset from <https://data.mendeley.com/datasets/h6n5srjjyw/1> and unzip it.
2. Copy its four stage folders into `Banana Ripeness Dataset/` at the repository root. Rename `Half_Ripe` to `Half-ripe`: the folder names are the labels the app shows.

   ```text
   Banana Ripeness Dataset/
       Unripe/
       Half-ripe/
       Ripe/
       Overripe/
   ```

3. Keep the apple dataset (`Apple Ripeness Levels Image Dataset/`) in place too: every second apple photo teaches the banana model that an apple is "Not Banana".
4. From the repository root, run:

   ```bash
   python "Model Training/train_final_model.py" --fruit banana
   ```

The dataset folder is ignored by Git. Trained on all 1,960 photos, the model gave the right stage for about 80% of banana photos in 5-fold cross-validation (Unripe 89.5%, Half-ripe 77.9%, Ripe 78.4%, Overripe 77.9%). It rejected 98.6% of the "Not Banana" examples (leaves, apples, and the apple pieces banana mode cuts out) and wrongly rejected 0.4% of real bananas.

The photos show five Indonesian banana varieties, one at a time, on a plain background. One variety, Ambon Lumut, stays green when ripe, so a green banana is not always unripe.

Banana photos: Mutrofin S., Fatichah C., Yuniarti A., Setiawan E. (2025). *BananaID*. Mendeley Data, V1. doi:[10.17632/h6n5srjjyw.1](https://doi.org/10.17632/h6n5srjjyw.1). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Common setup problems

- **`ModuleNotFoundError`**: activate the virtual environment and reinstall `requirements.txt`.
- **Classifier unavailable**: confirm that `Model Training/svm_final_model.pkl` (apples) or `Model Training/svm_banana_model.pkl` (bananas) exists and run Streamlit from the repository root.
- **Google sign-in fails**: check the Supabase URL, publishable key, Google provider, and allowed redirect URL.
- **Camera does not start**: allow camera access in the browser, close other applications using the webcam, and use HTTPS for remote deployments.
- **Gemini warning in a report**: set `GEMINI_API_KEY`, or continue using the built-in fallback summary.
