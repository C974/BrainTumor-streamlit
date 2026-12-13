import os

# Keep model loading on the standard Hugging Face model cache. This prevents
# unnecessary community-kernel metadata requests during app startup.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import streamlit as st
from PIL import Image
from pathlib import Path
from db import (get_database, hash_password, verify_password, 
               add_chat_history, get_chat_history, clear_chat_history)
from datetime import datetime
import numpy as np
import io
import time
from itertools import combinations
from image_preprocessing import MRIImagePreprocessor

st.set_page_config(page_title="Brain Tumor Classifier", page_icon="🧠", layout="wide")

# Initialize MongoDB connection
@st.cache_resource
def get_cached_database():
    return get_database()

def get_app_database():
    """Connect on demand so the login screen can render before Atlas is used."""
    try:
        return get_cached_database()
    except RuntimeError:
        st.error("MongoDB is not configured. Set MONGODB_URI in local or Streamlit secrets.")
        st.stop()

def show_mongodb_error(error):
    """Give a safe troubleshooting hint without displaying the connection URI."""
    error_name = type(error).__name__
    if error_name == "ServerSelectionTimeoutError":
        hint = "Check Atlas Network Access and confirm the cluster host in MONGODB_URI."
    elif error_name == "OperationFailure":
        hint = "Check the database username, URL-encoded password, and database-user permissions."
    elif error_name in {"ConfigurationError", "InvalidURI"}:
        hint = "Check the MONGODB_URI format and URL-encode special characters in the password."
    else:
        hint = "Check the MONGODB_URI secret and Atlas network access."
    st.error(f"MongoDB connection failed ({error_name}). {hint}")

# Initialize session state variables
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if 'username' not in st.session_state:
    st.session_state['username'] = None
if 'signup' not in st.session_state:
    st.session_state['signup'] = False
if 'history' not in st.session_state:
    st.session_state['history'] = []
if 'chat_title' not in st.session_state:
    st.session_state['chat_title'] = "New Chat"
if 'session_id' not in st.session_state:
    st.session_state['session_id'] = datetime.now().strftime("%Y%m%d_%H%M%S")

# User authentication

# Define class_labels at the module level
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_ID = "apple/mobilevit-small"
class_labels = ["glioma", "meningioma", "notumor", "pituitary"]

# Update export function to ensure class_labels is available
def export_chat_history_to_pdf(history, username, session_id=None):
    from fpdf import FPDF

    global class_labels  # Make sure we can access the global class_labels
    
    if not history:
        raise ValueError("No chat history to export")
    
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # Filter by session_id if provided
    if session_id:
        history = [chat for chat in history if chat.get('session_id') == session_id]
    
    # Group chats by session
    sessions = {}
    for chat in history:
        chat_session_id = chat.get('session_id', chat['timestamp'].split()[0])
        if chat_session_id not in sessions:
            sessions[chat_session_id] = []
        sessions[chat_session_id].append(chat)
    
    for sess_id, chats in sessions.items():
        pdf.add_page()
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(200, 10, txt=f"Session: {sess_id}", ln=True, align='C')
        
        # Add session title if exists
        session_title = chats[0].get('chat_title', 'Untitled Session')
        pdf.set_font("Arial", 'B', 14)
        pdf.cell(200, 10, txt=f"Title: {session_title}", ln=True)
        
        for chat in sorted(chats, key=lambda x: x['timestamp']):
            pdf.add_page()
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(200, 10, txt=f"Time: {chat['timestamp']}", ln=True)
            pdf.cell(200, 10, txt=f"Image: {chat['image']}", ln=True)
            pdf.cell(200, 10, txt=f"Model: {chat['model_name']}", ln=True)
            
            if 'comparison_results' in chat:
                pdf.cell(200, 10, txt="Comparison Results:", ln=True)
                # Save comparison chart using matplotlib
                fig = display_comparison_chart_for_pdf([{
                    "name": r["model"],
                    "probabilities": [r["probabilities"]], 
                    "predicted_class_idx": class_labels.index(r["predicted_class"])
                } for r in chat['comparison_results']], class_labels)
                
                chart_path = f"temp_comparison_{chat['timestamp'].replace(':', '-')}.png"
                fig.savefig(chart_path, bbox_inches='tight')
                pdf.image(chart_path, x=10, w=190)
                os.remove(chart_path)
                
                for result in chat['comparison_results']:
                    pdf.cell(200, 10, txt=f"Model: {result['model']}", ln=True)
                    pdf.cell(200, 10, txt=f"Prediction: {result['predicted_class']}", ln=True)
                    pdf.cell(200, 10, txt=f"Confidence: {result['confidence']*100:.1f}%", ln=True)
            else:
                # Save single prediction chart using matplotlib
                fig = create_prediction_chart_for_pdf([chat['probabilities']], class_labels)
                chart_path = f"temp_single_{chat['timestamp'].replace(':', '-')}.png"
                fig.savefig(chart_path, bbox_inches='tight')
                pdf.cell(200, 10, txt=f"Prediction: {chat['predicted_class']}", ln=True)
                pdf.cell(200, 10, txt=f"Confidence: {chat['confidence']*100:.1f}%", ln=True)
                pdf.image(chart_path, x=10, w=190)
                os.remove(chart_path)
            
            if chat.get('attack_type') and chat['attack_type'] != "None":
                pdf.cell(200, 10, txt=f"Attack: {chat['attack_type']}", ln=True)
    
    # Return bytes for a browser download; deployed app filesystems are ephemeral.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"brain_tumor_report_{username}_{timestamp}.pdf"
    if session_id:
        filename = f"brain_tumor_report_{username}_{session_id}_{timestamp}.pdf"
    return bytes(pdf.output()), filename

def create_prediction_chart_for_pdf(probabilities, class_labels, title="Prediction Probabilities"):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    plt.bar(class_labels, [float(p) * 100 for p in probabilities[0]])
    plt.title(title)
    plt.ylabel('Confidence (%)')
    plt.xlabel('Class')
    plt.ylim(0, 100)
    
    # Add value labels on top of each bar
    for i, v in enumerate([float(p) * 100 for p in probabilities[0]]):
        plt.text(i, v + 1, f'{v:.1f}%', ha='center')
    
    return plt

def display_comparison_chart_for_pdf(models_data, class_labels):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 6))
    bar_width = 0.8 / len(models_data)
    
    for idx, model_data in enumerate(models_data):
        x = np.arange(len(class_labels)) + idx * bar_width
        values = [float(p) * 100 for p in model_data["probabilities"][0]]
        plt.bar(x, values, bar_width, label=model_data["name"])
        
        # Add value labels
        for i, v in enumerate(values):
            plt.text(x[i], v + 1, f'{v:.1f}%', ha='center', va='bottom', rotation=90)
    
    plt.xlabel('Class')
    plt.ylabel('Confidence (%)')
    plt.title('Model Comparison')
    plt.xticks(np.arange(len(class_labels)) + bar_width * (len(models_data)-1)/2, class_labels)
    plt.legend()
    plt.ylim(0, 100)
    
    return plt

def create_prediction_chart(probabilities, class_labels, title="Prediction Probabilities"):
    import plotly.graph_objects as go

    fig = go.Figure(data=[
        go.Bar(
            x=class_labels,
            y=[float(p) * 100 for p in probabilities[0]],
            text=[f'{float(p)*100:.1f}%' for p in probabilities[0]],
            textposition='auto',
            marker_color='rgb(26, 118, 255)'
        )
    ])
    
    fig.update_layout(
        title=title,
        yaxis_title='Confidence (%)',
        xaxis_title='Class',
        yaxis_range=[0,100],
        template='plotly_white'
    )
    
    return fig

def display_comparison_chart(models_data, class_labels):
    import plotly.graph_objects as go

    fig = go.Figure()
    for model_data in models_data:
        fig.add_trace(go.Bar(
            name=model_data["name"],
            x=class_labels,
            y=[float(p) * 100 for p in model_data["probabilities"][0]],
            text=[f'{float(p)*100:.1f}%' for p in model_data["probabilities"][0]],
            textposition='auto'
        ))
    
    fig.update_layout(
        title="Model Comparison",
        yaxis_title='Confidence (%)',
        xaxis_title='Class',
        yaxis_range=[0,100],
        barmode='group',
        template='plotly_white'
    )
    
    return fig

def login():
    st.title("Brain Tumor Classification Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        try:
            user = get_app_database()["users"].find_one({"username": username})
        except Exception as error:
            show_mongodb_error(error)
            return
        if user and verify_password(password, user["password"]):
            st.session_state.logged_in = True
            st.session_state.username = username
            st.success("Login successful!")
        else:
            st.error("Invalid username or password")

def signup():
    st.title("Brain Tumor Classification Signup")
    
    if st.button("← Back to Login"):
        st.session_state.signup = False
        st.rerun()
    
    with st.form("signup_form"):
        username = st.text_input("Choose a Username")
        password = st.text_input("Choose a Password", type="password")
        confirm_password = st.text_input("Confirm Password", type="password")
        
        submitted = st.form_submit_button("Sign Up")
        if submitted:
            # Validate empty fields
            if not username or not password or not confirm_password:
                st.error("Please fill in all fields")
                return
            
            # Validate username length
            if len(username) < 3:
                st.error("Username must be at least 3 characters long")
                return
            
            # Validate username characters
            if not username.isalnum():
                st.error("Username must contain only letters and numbers")
                return
                
            # Check if username exists
            try:
                users_collection = get_app_database()["users"]
                if users_collection.find_one({"username": username}):
                    st.error("Username already exists")
                    return
            except Exception as error:
                show_mongodb_error(error)
                return
                
            # Password validation
            if len(password) < 6:
                st.error("Password must be at least 6 characters long")
                return
                
            if password != confirm_password:
                st.error("Passwords do not match")
                return
            
            # Create new user
            hashed_password = hash_password(password)
            try:
                get_app_database()["users"].insert_one({
                    "username": username,
                    "password": hashed_password
                })
            except Exception:
                st.error("Could not save the account. Check the MongoDB connection and Atlas permissions.")
                return
            st.success("Signup successful! Please login.")
            st.session_state.signup = False
            st.rerun()

def logout():
    st.session_state.logged_in = False

if 'signup' not in st.session_state:
    st.session_state.signup = False

if not st.session_state.logged_in:
    if st.session_state.signup:
        signup()
    else:
        login()
        if st.button("Need an account? Signup"):
            st.session_state.signup = True
    st.stop()
else:
    st.sidebar.button("Logout", on_click=logout)
    db = get_app_database()
    chat_history_collection = db["chat_history"]

    # Create tabs for main content
    tab1, tab2 = st.tabs(["Classification", "Chat History"])
    
    with tab1:
        st.title("Brain Tumor Classification")

        # Interaction history
        if 'history' not in st.session_state:
            st.session_state.history = get_chat_history(db, st.session_state.username)

        # Add export button for current session
        if st.session_state.history:
            current_session_chats = [
                chat for chat in st.session_state.history 
                if chat.get('session_id') == st.session_state.session_id
            ]
            if current_session_chats:
                if st.button("📥 Export Current Session"):
                    try:
                        pdf_data, pdf_filename = export_chat_history_to_pdf(
                            current_session_chats, st.session_state.username, st.session_state.session_id
                        )
                        st.download_button("Download session PDF", pdf_data, file_name=pdf_filename, mime="application/pdf", key="download_current_session")
                    except Exception as e:
                        st.error(f"Export failed: {str(e)}")

        def discover_models():
            models_dir = PROJECT_DIR / "models"
            found = {}
            legacy = {
                "Clean Model": (models_dir / "fine_tuned_brain_tumor_model.pth", "raw"),
                "Exposure Model": (models_dir / "fine_tuned_brain_tumor_model_with_exposure.pth", "raw"),
                "Distortion Model": (models_dir / "fine_tuned_brain_tumor_model_with_distortion.pth", "raw"),
                "Combined Model": (models_dir / "fine_tuned_brain_tumor_model_with_noise_and_exposure_combined.pth", "raw"),
            }
            for name, (path, mode) in legacy.items():
                if path.is_file():
                    found[name] = (path, mode)
            experiment_names = {
                "baseline": "Baseline",
                "gaussian_noise": "Gaussian Noise Trained",
                "exposure": "Exposure Trained",
                "combined_noise_exposure": "Combined Trained",
                "curriculum_corruption": "Curriculum Trained",
            }
            for path in sorted((models_dir / "experiments").glob("*/*.pth")):
                title = experiment_names.get(path.stem, path.stem.replace("_", " ").title())
                name = f"{title} ({path.parent.name})"
                found[name] = (path, path.parent.name)
            return found

        available_models = discover_models()
        if not available_models:
            st.info("No trained checkpoints are present yet. Train a model in the notebook, then deploy the resulting .pth checkpoint under the models folder.")
            st.stop()

        model_options = list(available_models)
        if len(available_models) > 1:
            model_options.extend([f"Compare {left} vs {right}" for left, right in combinations(available_models, 2)])
            model_options.append("Compare All Models")
        selected_model = st.sidebar.selectbox("Select Model", model_options)
        selected_attack = st.sidebar.selectbox("Select Attack", ["None", "Gaussian Noise", "Exposure"])

        def add_gaussian_noise(image, std=0.1):
            import torch

            return torch.clamp(image + torch.randn_like(image) * std, 0.0, 1.0)

        def adjust_exposure(image, exposure_factor_range=(0.5, 1.5)):
            import torch

            factor = np.random.uniform(*exposure_factor_range)
            return torch.clamp(image * factor, 0.0, 1.0)

        def prepare_model_inputs(image, image_processor, device, preprocessing_mode, attack):
            import torch

            processed_image = MRIImagePreprocessor(preprocessing_mode)(image)
            # Match notebook input exactly: fixed 224x224 RGB tensor, then processor normalization.
            pixels = torch.from_numpy(np.asarray(processed_image).copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
            # Transformers releases differ in whether processor settings are
            # exposed as attributes. The serialized processor config is stable.
            processor_config = image_processor.to_dict()
            image_mean = getattr(image_processor, "image_mean", None)
            image_std = getattr(image_processor, "image_std", None)
            if image_mean is None:
                image_mean = processor_config.get("image_mean", (0.5, 0.5, 0.5))
            if image_std is None:
                image_std = processor_config.get("image_std", (0.5, 0.5, 0.5))
            mean = torch.tensor(image_mean).view(1, 3, 1, 1)
            std = torch.tensor(image_std).view(1, 3, 1, 1)
            if attack == "Gaussian Noise":
                pixels = add_gaussian_noise(pixels)
            elif attack == "Exposure":
                pixels = adjust_exposure(pixels)
            return {"pixel_values": ((pixels - mean) / std).to(device)}

        @st.cache_resource
        def get_mobilevit_cache_path():
            """Cache only the model and processor files this app needs."""
            from huggingface_hub import snapshot_download

            return snapshot_download(
                repo_id=MODEL_ID,
                allow_patterns=[
                    "config.json",
                    "preprocessor_config.json",
                    "pytorch_model.bin",
                    "model.safetensors",
                    "*.safetensors",
                ],
            )

        # Bound cached models so "Compare All Models" does not keep all 20
        # checkpoints resident in a small Community Cloud instance.
        @st.cache_resource(max_entries=2)
        def load_model(model_path, preprocessing_mode):
            import torch
            from transformers import MobileViTForImageClassification, MobileViTImageProcessor

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            local_model_path = get_mobilevit_cache_path()
            model = MobileViTForImageClassification.from_pretrained(
                local_model_path,
                num_labels=len(class_labels),
                ignore_mismatched_sizes=True,
                local_files_only=True,
            )
            state_dict = torch.load(model_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict, strict=True)
            model = model.to(device).eval()
            image_processor = MobileViTImageProcessor.from_pretrained(
                local_model_path, local_files_only=True
            )
            return model, image_processor, device, preprocessing_mode

        # Upload image
        uploaded_file = st.file_uploader("Upload an MRI image", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", width=300)

            if st.button("Classify"):
                import torch

                # Initialize variables for comparison results
                comparison_data = None
                models_data = []
                
                with st.spinner("Classifying..."):
                    if selected_model in available_models:
                        model_path, preprocessing_mode = available_models[selected_model]
                        model, image_processor, device, preprocessing_mode = load_model(str(model_path), preprocessing_mode)
                        inputs = prepare_model_inputs(image, image_processor, device, preprocessing_mode, selected_attack)

                        with torch.no_grad():
                            outputs = model(**inputs)
                            logits = outputs.logits
                            probabilities = torch.softmax(logits, dim=-1)
                            predicted_class_idx = torch.argmax(probabilities, dim=-1).item()

                        probabilities = probabilities.cpu()

                        st.subheader("Classification Results")
                        st.write(f"**Predicted Class**: {class_labels[predicted_class_idx]}")
                        st.write(f"**Confidence**: {probabilities[0][predicted_class_idx] * 100:.1f}%")
                        
                        # Display interactive chart
                        fig = create_prediction_chart(probabilities, class_labels)
                        st.plotly_chart(fig, use_container_width=True)

                        # Save interaction history with timestamp
                        interaction = {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "session_id": st.session_state.session_id,
                            "image": uploaded_file.name,
                            "predicted_class": class_labels[predicted_class_idx],
                            "confidence": float(probabilities[0][predicted_class_idx].item()),
                            "probabilities": [float(p) for p in probabilities[0].tolist()],
                            "model_name": selected_model,
                            "attack_type": selected_attack,
                            "chat_title": st.session_state.chat_title  # Add chat_title to interaction
                        }
                        
                        # Save to MongoDB and update session state
                        add_chat_history(db, st.session_state.username, interaction)
                        st.session_state.history = get_chat_history(db, st.session_state.username)

                    elif selected_model.startswith("Compare"):
                        is_all_models = selected_model == "Compare All Models"
                        model_names = list(available_models) if is_all_models else selected_model.replace("Compare ", "").split(" vs ")
                        
                        for model_name in model_names:
                            model_path, preprocessing_mode = available_models[model_name.strip()]
                            model, image_processor, device, preprocessing_mode = load_model(str(model_path), preprocessing_mode)
                            inputs = prepare_model_inputs(image, image_processor, device, preprocessing_mode, selected_attack)
                            
                            with torch.no_grad():
                                outputs = model(**inputs)
                                logits = outputs.logits
                                probabilities = torch.softmax(logits, dim=-1)
                                predicted_class_idx = torch.argmax(probabilities, dim=-1).item()
                                
                            models_data.append({
                                "name": model_name.strip(),
                                "probabilities": probabilities.cpu(),
                                "predicted_class_idx": predicted_class_idx
                            })
                        
                        # Display results and charts
                        for model_data in models_data:
                            st.subheader(f"Classification Results ({model_data['name']})")
                            st.write(f"**Predicted Class**: {class_labels[model_data['predicted_class_idx']]}")
                            st.write(f"**Confidence**: {model_data['probabilities'][0][model_data['predicted_class_idx']] * 100:.1f}%")
                            
                            st.write(f"**Probabilities for All Classes ({model_data['name']}):**")
                            for i, label in enumerate(class_labels):
                                st.write(f"{label}:")
                                st.progress(int(model_data['probabilities'][0][i] * 100))

                        # Display comparison chart
                        fig = display_comparison_chart(models_data, class_labels)
                        st.plotly_chart(fig, use_container_width=True)

                        # Create comparison data structure
                        comparison_data = {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "session_id": st.session_state.session_id,
                            "image": uploaded_file.name,
                            "model_name": selected_model,
                            "attack_type": selected_attack,
                            "is_comparison": True,
                            "comparison_results": [{
                                "model": data["name"],
                                "predicted_class": class_labels[data["predicted_class_idx"]],
                                "confidence": float(data["probabilities"][0][data["predicted_class_idx"]].item()),
                                "probabilities": [float(p) for p in data["probabilities"][0].tolist()]
                            } for data in models_data],
                            "chat_title": st.session_state.chat_title  
                        }
                        
                        # Save comparison results
                        if comparison_data:
                            add_chat_history(db, st.session_state.username, comparison_data)
                            st.session_state.history = get_chat_history(db, st.session_state.username)

    with tab2:
        st.title("Chat History")
        
        # Create a container for state management
        state_container = st.container()
        
        with state_container:
            # Display all chats grouped by session
            chats = get_chat_history(db, st.session_state.username)
            if chats:
                # Group chats by session
                sessions = {}
                for chat in chats:
                    session_id = chat.get('session_id', chat['timestamp'].split()[0])
                    if session_id not in sessions:
                        sessions[session_id] = []
                    sessions[session_id].append(chat)
                
                # Sort sessions by date (newest first)
                sorted_sessions = dict(sorted(sessions.items(), key=lambda x: x[0], reverse=True))
                
                for session_id, session_chats in sorted_sessions.items():
                    with st.expander(f"Session: {session_id}", expanded=True):
                        col1, col2, col3 = st.columns([2, 1, 1])
                        
                        with col1:
                            new_title = st.text_input(
                                "Chat Name", 
                                value=session_chats[0].get('chat_title', 'Untitled Chat'),
                                key=f"title_{session_id}"
                            )
                        with col2:
                            if st.button("💾 Save Name", key=f"rename_{session_id}"):
                                with st.spinner("Updating..."):
                                    chat_history_collection.update_many(
                                        {'username': st.session_state.username, 'session_id': session_id},
                                        {'$set': {'chat_title': new_title}}
                                    )
                                    st.session_state.history = get_chat_history(db, st.session_state.username)
                                    st.success("Updated!")
                                    time.sleep(0.5)
                                    st.rerun()
                        with col3:
                            if st.button("📥 Export Session", key=f"export_{session_id}"):
                                try:
                                    pdf_data, pdf_filename = export_chat_history_to_pdf(chats, st.session_state.username, session_id)
                                    st.download_button("Download session PDF", pdf_data, file_name=pdf_filename, mime="application/pdf", key=f"download_{session_id}")
                                except Exception as e:
                                    st.error(f"Export failed: {str(e)}")
                        
                        # Display chat entries
                        for i, chat in enumerate(sorted(session_chats, key=lambda x: x['timestamp'])):
                            with st.container():
                                st.write("---")
                                st.write(f"**Time**: {chat['timestamp']}")
                                st.write(f"**Image**: {chat['image']}")
                                st.write(f"**Model**: {chat['model_name']}")
                                
                                if chat.get('is_comparison', False):
                                    st.write("**Comparison Results:**")
                                    for result in chat['comparison_results']:
                                        st.write(f"*{result['model']}*")
                                        st.write(f"Predicted: {result['predicted_class']}")
                                        st.write(f"Confidence: {result['confidence']*100:.1f}%")
                                        
                                        # Create chart for each model in comparison
                                        fig = create_prediction_chart(
                                            [result['probabilities']], 
                                            class_labels,
                                            f"Results for {result['model']}"
                                        )
                                        st.plotly_chart(fig, use_container_width=True, 
                                                      key=f"chart_{session_id}_{chat['timestamp']}_{result['model']}")
                                    
                                    # Add comparison chart
                                    fig = display_comparison_chart([{
                                        "name": r["model"],
                                        "probabilities": [r["probabilities"]],
                                        "predicted_class_idx": class_labels.index(r["predicted_class"])
                                    } for r in chat['comparison_results']], class_labels)
                                    st.plotly_chart(fig, use_container_width=True, 
                                                  key=f"comparison_{session_id}_{chat['timestamp']}")
                                else:
                                    # Regular single model results display
                                    try:
                                        st.write(f"**Predicted Class**: {chat['predicted_class']}")
                                        st.write(f"**Confidence**: {chat['confidence']*100:.1f}%")
                                        
                                        fig = create_prediction_chart(
                                            [chat['probabilities']], 
                                            class_labels,
                                            f"Prediction Results"
                                        )
                                        st.plotly_chart(fig, use_container_width=True, 
                                                      key=f"chart_{session_id}_{chat['timestamp']}")
                                    except KeyError as e:
                                        st.error(f"Error displaying results: Missing {str(e)}")
                                
                                if chat.get('attack_type') and chat['attack_type'] != "None":
                                    st.write(f"**Attack Type**: {chat['attack_type']}")
                                
                                # Update delete button with better state management
                                delete_key = f"delete_{session_id}_{chat['timestamp']}"
                                confirm_key = f"confirm_{delete_key}"
                                
                                col1, col2 = st.columns([4, 1])
                                with col2:
                                    if st.button("🗑️ Delete", key=delete_key):
                                        st.session_state[confirm_key] = True
                                    
                                    if st.session_state.get(confirm_key, False):
                                        if st.button("✓ Yes", key=f"yes_{confirm_key}"):
                                            chat_history_collection.delete_one({
                                                'username': st.session_state.username,
                                                'timestamp': chat['timestamp']
                                            })
                                            st.session_state.history = get_chat_history(db, st.session_state.username)
                                            del st.session_state[confirm_key]
                                            st.rerun()
                                        if st.button("✗ No", key=f"no_{confirm_key}"):
                                            del st.session_state[confirm_key]
                                            st.rerun()
                        
                        # Session deletion with confirmation
                        if st.button("Delete Entire Session", key=f"del_session_{session_id}", type="secondary"):
                            session_delete_key = f"delete_session_{session_id}"
                            st.session_state[session_delete_key] = True
                            
                            if st.session_state.get(session_delete_key):
                                col1, col2 = st.columns(2)
                                with col1:
                                    if st.button("✓ Yes, delete all", key=f"confirm_{session_delete_key}"):
                                        with st.spinner("Deleting session..."):
                                            chat_history_collection.delete_many({
                                                'username': st.session_state.username,
                                                'session_id': session_id
                                            })
                                            st.session_state[session_delete_key] = False
                                            st.session_state.history = get_chat_history(db, st.session_state.username)
                                            time.sleep(0.5)
                                            st.rerun()
                                with col2:
                                    if st.button("✗ Cancel", key=f"cancel_{session_delete_key}"):
                                        st.session_state[session_delete_key] = False
                                        st.rerun()

        # Export button
        if st.button("Export Chat History"):
            try:
                pdf_data, pdf_filename = export_chat_history_to_pdf(chats, st.session_state.username)
                st.download_button("Download chat history PDF", pdf_data, file_name=pdf_filename, mime="application/pdf", key="download_all_history")
            except Exception as e:
                st.error(f"Error exporting chat history: {str(e)}")

    # Move the About section to the sidebar
    st.sidebar.subheader("About")
    st.sidebar.write("""
    This application uses a fine-tuned MobileViT model for brain tumor classification.
    The vision is to leverage AI to assist in medical diagnostics, providing accurate and
    efficient analysis of MRI images to detect brain tumors.
    """)

    # Update comparison visualization
    def display_comparison_chart(models_data, class_labels):
        fig = go.Figure()
        for model_data in models_data:
            fig.add_trace(go.Bar(
                name=model_data["name"],
                x=class_labels,
                y=[float(p) * 100 for p in model_data["probabilities"][0]],
                text=[f'{float(p)*100:.1f}%' for p in model_data["probabilities"][0]],
                textposition='auto'
            ))
        
        fig.update_layout(
            title="Model Comparison",
            yaxis_title='Confidence (%)',
            xaxis_title='Class',
            yaxis_range=[0,100],
            barmode='group',
            template='plotly_white'
        )
        
        return fig





