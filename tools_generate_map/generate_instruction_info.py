import json
import multiprocessing
import os

from openai import OpenAI
from tqdm import tqdm  # For progress tracking


def extract_elements_from_instruction(args):
    """
    Process a single instruction and extract elements.
    Modified to accept a tuple of arguments for multiprocessing compatibility.
    """
    instruction, output_file = args

    # Skip if output file already exists
    if os.path.exists(output_file):
        return f"Skipped (already exists): {output_file}"

    try:
        client = OpenAI(
            base_url="https://xxx.openai.azure.com/",  # Replace with your Azure OpenAI endpoint
            api_key="sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"  # Replace with your actual API key,
        )
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Extract the following information and format as JSON."},
                {
                    "role": "user",
                    "content": f"""Analyze the drone navigation instruction and extract significant targets and objects that are relevant to navigation or task execution. Focus on prominent objects and avoid irrelevant elements like background or environment features. 
                 Only return the base noun of each object. Do not include any adjectives, descriptive words, or modifiers.  Format the output as: {{'surroundings': ['object1', 'object2', ...]}}\n
                 The instruction is: \n {instruction}
                 """,
                },
            ],
            response_format={"type": "json_object"},
            timeout=30,
        )

        # Parse response content
        response_content = completion.choices[0].message.content
        extracted_elements = json.loads(response_content)

        # Save to file
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w") as json_file:
            json.dump(extracted_elements, json_file, indent=4)

        return f"Processed: {output_file}"

    except Exception as e:
        error_msg = f"Error processing {output_file}: {str(e)}"
        with open("./error.txt", "a", encoding="utf-8") as f:
            f.write(f"{output_file}: {str(e)}\n")
        return error_msg


def list_folders(directory):
    try:
        all_items = os.listdir(directory)
        folders = [item for item in all_items if os.path.isdir(os.path.join(directory, item))]
        return folders
    except Exception as e:
        print(f"Error listing folders in {directory}: {e}")
        return []


def get_tasks(root_dir):
    tasks = []
    map_names = sorted(list_folders(root_dir))

    for map_name in map_names:
        map_path = os.path.join(root_dir, map_name)
        traj_names = sorted(list_folders(map_path))

        for traj_name in traj_names:
            desc_file = os.path.join(root_dir, map_name, traj_name, "object_description.json")
            output_file = os.path.join(root_dir, map_name, traj_name, "instruction_info.json")

            # Skip if description file doesn't exist or output already exists
            if not os.path.exists(desc_file) or os.path.exists(output_file):
                print("skip")
                continue

            try:
                with open(desc_file, "r") as f:
                    descriptions = json.load(f)
                    instruction = descriptions[0]  # Take the first element as the instruction

                # Add to task list
                tasks.append((instruction, output_file))
            except Exception as e:
                with open("./error.txt", "a", encoding="utf-8") as f:
                    f.write(f"Error reading {desc_file}: {str(e)}\n")

    return tasks


def main():
    root_dir = "./data/train_dataset"

    # Create an error log file
    with open("./error.txt", "w", encoding="utf-8") as f:
        f.write("Error log for multiprocessing execution\n")

    # Get all tasks
    print("Collecting tasks...")
    tasks = get_tasks(root_dir)
    print(f"Found {len(tasks)} tasks to process")

    # Determine number of processes (adjust based on your system)
    num_processes = multiprocessing.cpu_count() - 1  # Leave one CPU free
    # num_processes=8
    print(f"Using {num_processes} processes")

    # Create and start the process pool
    with multiprocessing.Pool(processes=num_processes) as pool:
        # Process tasks with progress bar
        results = []
        for result in tqdm(pool.imap_unordered(extract_elements_from_instruction, tasks), total=len(tasks)):
            results.append(result)
            # Optionally print results as they complete
            print(result)

    # Summary
    print(f"Completed processing {len(tasks)} tasks")
    print(f"Check error.txt for any errors that occurred during processing")


if __name__ == "__main__":
    main()
