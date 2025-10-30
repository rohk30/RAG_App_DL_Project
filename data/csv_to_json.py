import pandas as pd
import json

# Load CSV
path_to_data_csv = '/Users/ananyaambekar/Desktop/RAG_App/data.csv'
df = pd.read_csv(path_to_data_csv)

# Build JSON-like structure
records = []
for i, row in df.iterrows():
    record = {
        "id": f"doc_{i+1}",
        "title": row["exercise_name"],
        "text": (
            f"Activity: {row['type_of_activity']}, Equipment: {row['type_of_equipment']}, "
            f"Body Part: {row['body_part']}, Type: {row['type']}, "
            f"Muscle Groups: {row['muscle_groups_activated']}. "
            f"Instructions: {row['instructions']}"
        )
    }
    records.append(record)

# Save to JSON file
# output_path = "/Users/ananyaambekar/Desktop/RAG_App/data/knowledge_base.json"
output_path = 'data/knowledge_base.json'
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

print(f"✅ JSON saved to: {output_path}")
print(json.dumps(records[:3], indent=2))  # show first 3 as preview