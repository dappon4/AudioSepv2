import os
import argparse
import json
import pathlib
import torchaudio
from tqdm import tqdm

def generate_datafile(input_dir, caption_dir, output_file, sr):
    audio_files = os.listdir(input_dir)
    # print(audio_files)
    captions = json.load(open(caption_dir, 'r'))["data"]
    data = {"data": []}
    for caption in tqdm(captions):
        file_name = caption['wav']
        if file_name in audio_files:
            audio_data, _ = torchaudio.load(os.path.join(input_dir, file_name))
            if audio_data.size(1) < sr:
                continue
            entry = {
                "wav": os.path.relpath(os.path.join(input_dir, file_name), pathlib.Path(os.getcwd()).parent),
                "caption": caption.get("caption", "")
            }
            data["data"].append(entry)
        else:
            print(f"Warning: {file_name} not found in {input_dir}")

    with open(output_file, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Datafile generated at: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a datafile listing all .wav files in a directory.")
    parser.add_argument("--data_folder", type=str, default="../../datasets/fsd50k/FSD50K.eval_audio",help="Directory to search for .wav files")
    parser.add_argument("--caption", type=str, default="../../datasets/fsd50k/captions/fsd50k_eval_auto_caption.json", help="Optional caption to include in the datafile")
    parser.add_argument("--output_file", type=str, default="data.json", help="Output file to write the list of .wav files")
    parser.add_argument("--sr", type=int, default=32000, help="Sampling rate of audio files")

    args = parser.parse_args()

    generate_datafile(args.data_folder, args.caption, args.output_file, args.sr)