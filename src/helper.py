
import os
import torch
import torch.nn.functional  as F
import torchvision.transforms as transforms
from src.graph import chat_graph
import pandas as pd

import cv2
import numpy as np


from langchain_core.messages import HumanMessage, SystemMessage



def crop_recommendation_prediction(input_list, loaded_model, label_encoder, preprocessor):
    """
    Predicts top 3 crop labels from 7 soil features using the provided model and encoders.
    """
    print("Starting crop recommendation prediction...")
    print(f"Received input list: {input_list}")

    # Validate input length
    assert len(input_list) == 7, "Input must have exactly 7 features."

    # Convert to 2D DataFrame
    input_df = pd.DataFrame([input_list], columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
    print("Converted input to DataFrame:")
    print(input_df)

    # Preprocess
    processed_input = preprocessor.transform(input_df)
    print("After preprocessing:")
    print(processed_input)

    # Convert to tensor
    input_tensor = torch.tensor(processed_input, dtype=torch.float32).to('cpu')
    print(f"Converted to tensor: {input_tensor.shape}")
    print(input_tensor)

    # Predict
    loaded_model.eval()
    with torch.no_grad():
        logits = loaded_model(input_tensor)
        print("Logits from model:")
        print(logits)
        probs = F.softmax(logits, dim=1)
        print("Probabilities after softmax:")
        print(probs)

    topk_probs, topk_indices = torch.topk(probs, k=3, dim=1)
    print(f"Top 3 indices: {topk_indices}")
    print(f"Top 3 probabilities: {topk_probs}")

    topk_indices = topk_indices.tolist()[0]
    topk_probs = topk_probs.tolist()[0]

    topk_labels = label_encoder.inverse_transform(topk_indices)
    print(f"Predicted top 3 labels: {topk_labels}")

    result = {
        "top_3_predictions": [
            {"label": label, "probability": round(float(prob), 4)}
            for label, prob in zip(topk_labels, topk_probs)
        ]
    }
    print("Final prediction response:")
    print(result)

    return result




def soil_type_prediction(img, soil_type_model):
    """
    Returns soil type probabilities for an input image using the given model.
    """
    print("Starting soil_type_prediction...")
    class_names = ['Alluvial soil', 'Black Soil', 'Clay soil', 'Red soil']
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])
    input_image = transform(img).unsqueeze(0)
    print(f"Input image shape: {input_image.shape}")
    soil_type_model.eval()
    with torch.no_grad():
        output = soil_type_model(input_image)
        print(f"Model output: {output}")
        probs = F.softmax(output, dim=1)
        print(f"Probabilities: {probs}")
    prob_dict = {
        class_names[i]: round(probs[0][i].item(), 6)
        for i in range(len(class_names))
    }
    print("Prediction successful.")
    return prob_dict


def query_historic_data_llm(agent_executor,llm_gemini,query):
    """
    Answers user queries on historic crop data using an agent and Gemini LLM.
    """
    # ...existing code...



def chat_with_llm(config, query,imageUploaded=False,base64_image=None):
    """
    Streams chat responses from LLM, supporting optional image input.
    """
    # ...existing code...





def detect_weeds_from_image(image_bytes: bytes, weed_detector) -> bytes:
    """
    Detects weeds in an image using YOLO and returns the result as JPEG bytes.
    """
    # ...existing code...
