import os
import json
import base64
import fitz  # PyMuPDF
from groq import Groq
from dotenv import load_dotenv

# 1. Load the environment variables from the .env file
load_dotenv()

# 2. Initialize Groq using the environment variable
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    print("Error: GROQ_API_KEY not found. Check your .env file.")
    exit()

client = Groq(api_key=api_key)

# Supported models
TEXT_MODEL = "llama-3.1-8b-instant"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

# Shared extraction schema and instructions
JSON_SCHEMA_PROMPT = """
Analyze the provided document (text or image) from a university portal and extract key information into a strict JSON format.
Do not output markdown formatting, backticks, or any conversational text. Just the raw JSON object.

Expected JSON schema:
{
    "Department": "Name of department (e.g., Admin, CSE, Accounts, Academic, Unknown)",
    "Document_Type": "Type of document (e.g., Classroom Link, General Circular, Fee Notice, Exam Schedule, Syllabus)",
    "Action_Dates": ["YYYY-MM-DD"],
    "Summary": "A concise 1-sentence summary of the notice."
}
"""

def process_text_pdf(text, filename):
    """Processes native text using standard LLM inference."""
    prompt = f"{JSON_SCHEMA_PROMPT}\nDocument Filename: {filename}\nDocument Text:\n{text[:2500]}"
    
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=TEXT_MODEL,
        response_format={"type": "json_object"},
        temperature=0.1
    )
    return json.loads(response.choices[0].message.content)

def process_scanned_pdf(pdf_path, filename):
    """Renders scanned PDF page to an image and processes it via Groq Vision API."""
    doc = fitz.open(pdf_path)
    page = doc[0] # Focus on the first page for metadata categorization
    
    # Render page to a clean image file
    pix = page.get_pixmap(dpi=150)
    temp_img_path = "temp_scan.jpg"
    pix.save(temp_img_path)
    
    # Read and encode image to base64
    with open(temp_img_path, "rb") as img_file:
        base64_image = base64.b64encode(img_file.read()).decode("utf-8")
        
    # Clean up local temporary file immediately
    if os.path.exists(temp_img_path):
        os.remove(temp_img_path)

    # Send multi-modal request to Groq Vision
    response = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"{JSON_SCHEMA_PROMPT}\nDocument Filename: {filename}"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                    }
                ]
            }
        ],
        model=VISION_MODEL,
        response_format={"type": "json_object"},
        temperature=0.1
    )
    return json.loads(response.choices[0].message.content)

# --- Main Execution Loop ---
download_dir = "downloads"
processed_data = []

if not os.path.exists(download_dir):
    print(f"Error: The directory '{download_dir}' does not exist.")
    exit()

for filename in os.listdir(download_dir):
    if filename.endswith(".pdf"):
        print(f"\nProcessing: {filename}")
        filepath = os.path.join(download_dir, filename)
        
        # Open and check text presence
        doc = fitz.open(filepath)
        raw_text = "".join([page.get_text("text") for page in doc]).strip()
        doc.close()
        
        try:
            if len(raw_text) > 40:
                print("  -> Text detected. Using Cloud Text Extraction...")
                metadata = process_text_pdf(raw_text, filename)
            else:
                print("  -> Scanned image detected. Using Cloud Vision Extraction...")
                metadata = process_scanned_pdf(filepath, filename)
                
            document_record = {
                "filename": filename,
                "metadata": metadata,
                "content": raw_text if len(raw_text) > 40 else "[Scanned Image Document]"
            }
            processed_data.append(document_record)
            print(f"  -> Generated Tags:\n{json.dumps(metadata, indent=2)}")
            
        except Exception as e:
            print(f"  -> Failed processing {filename}: {str(e)}")

# Save the final consolidated dataset
output_file = "processed_notices.json"
with open(output_file, "w") as f:
    json.dump(processed_data, f, indent=4)

print(f"\nProcessing complete! All metadata saved to {output_file}")