# Deploy on Streamlit Community Cloud

## Repository contents

Keep these items in the public GitHub repository:

- `app.py`, `db.py`, and `image_preprocessing.py`
- `requirements.txt`
- `models/experiments/*/*.pth` (the app offers all 20 trained checkpoints)
- `.streamlit/secrets.toml.example` (a template only; it contains no credential)

The MRI dataset is excluded by `.gitignore`; it is not needed for inference. The
local Atlas credential file and `.streamlit/secrets.toml` are also ignored. Do
not commit either file or paste their contents into GitHub.

## Deploy

1. Push the prepared project files and model checkpoints to the public GitHub
   repository. Confirm the dataset and all real secrets are absent from the
   repository before pushing.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and choose
   **Create app**.
3. Select the GitHub repository, branch, and `app.py` as the main file path.
   Choose Python 3.12 in Advanced settings.
4. In Advanced settings, paste a `MONGODB_URI` entry into **Secrets**, using the
   actual URI from your private `atlas-credentials.env` file. Do not use the
   placeholder value in `.streamlit/secrets.toml.example`.
5. Deploy. The app downloads the MobileViT base configuration and processor on
   first inference, then loads the selected fine-tuned checkpoint from GitHub.

The login page can render before MongoDB is contacted. Login and signup require
the Atlas URI to be configured and Atlas network access to permit connections
from Streamlit Community Cloud. Use a database user with only the permissions
the app needs.

## Local run

Activate the `ml` Conda environment, then from the repository root run:

```powershell
streamlit run app.py
```

The app loads `MONGODB_URI` from `atlas-credentials.env` for local development.
The trained model checkpoints must stay in `models/experiments/<preprocessing>/`.
