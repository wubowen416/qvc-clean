import argparse
from pathlib import Path

import torchaudio
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jvs-dirpath", type=Path, default="data/jvs/jvs_ver1")
    parser.add_argument(
        "--vctk-dirpath", type=Path, default="data/vctk/VCTK-Corpus/VCTK-Corpus/wav48"
    )
    parser.add_argument(
        "--jvs-out-dirpath",
        type=Path,
        default="data/jvs/jvs_wav_preprocessed",
    )
    parser.add_argument(
        "--vctk-out-dirpath",
        type=Path,
        default="data/vctk/vctk_wav_preprocessed",
    )
    parser.add_argument("--dataset-dirpath", type=Path, default="datasets/jvs_vctk")
    args = parser.parse_args()

    filepaths = list(args.jvs_dirpath.glob("**/*.wav")) + list(
        args.vctk_dirpath.glob("**/*.wav")
    )
    out_filepaths = []
    for wav_filepath in tqdm(filepaths, desc="Processing WAV files"):
        if "jvs" in str(wav_filepath):
            utterance_type = wav_filepath.relative_to(args.jvs_dirpath).parts[1]
            if utterance_type not in ["nonpara30", "parallel100"]:
                continue
            spk_id = wav_filepath.relative_to(args.jvs_dirpath).parts[0]
            out_dirpath = args.jvs_out_dirpath
        elif "vctk" in str(wav_filepath):
            spk_id = wav_filepath.relative_to(args.vctk_dirpath).parts[0]
            out_dirpath = args.vctk_out_dirpath
        else:
            raise ValueError(f"Invalid file: {wav_filepath}")
        out_filepath = out_dirpath / spk_id / wav_filepath.name
        if out_filepath.exists():
            continue
        wav, sr = torchaudio.load(wav_filepath)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        out_filepath.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(out_filepath, wav, 16000)
        out_filepaths.append(out_filepath)

    train_filepaths, val_filepaths = train_test_split(
        out_filepaths, test_size=0.1, random_state=42
    )
    args.dataset_dirpath.mkdir(parents=True, exist_ok=True)
    with open(args.dataset_dirpath / "jvs_vctk_preprocessed_train.txt", "w") as f:
        for filepath in train_filepaths:
            f.write(f"{filepath}|\n")
    with open(args.dataset_dirpath / "jvs_vctk_preprocessed_val.txt", "w") as f:
        for filepath in val_filepaths:
            f.write(f"{filepath}|\n")


if __name__ == "__main__":
    main()
