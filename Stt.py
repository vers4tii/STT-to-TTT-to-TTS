"""
Module STT (Speech-to-Text)
----------------------------
Transcrit un fichier audio en texte à l'aide du modèle Whisper de OpenAI,
disponible via la bibliothèque `transformers` de HuggingFace.

Modèle utilisé : openai/whisper-large-v3
  - Supporte de nombreuses langues (dont le français)
  - Fonctionne entièrement en local
"""

import json
from pathlib import Path
from transformers import pipeline


def transcribe_audio(audio_path: str, language: str = "french") -> dict:
    """
    Transcrit un fichier audio en texte.

    Args:
        audio_path (str): Chemin vers le fichier audio (.wav, .mp3, .flac, etc.)
        language (str): Langue de l'audio (ex: "french", "english"). Par défaut "french".

    Returns:
        dict: Dictionnaire contenant :
              - "text" (str) : le texte transcrit
              - "source" (str) : le chemin du fichier audio source

    Raises:
        FileNotFoundError: Si le fichier audio n'existe pas.
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Fichier audio introuvable : {audio_path}")

    print(f"[STT] Chargement du modèle Whisper...")
    # Initialisation du pipeline de reconnaissance vocale automatique (ASR)
    asr_pipeline = pipeline(
        task="automatic-speech-recognition",
        model="openai/whisper-large-v3",
        generate_kwargs={"language": language},  # Force la langue pour plus de précision
    )

    print(f"[STT] Transcription de : {audio_path.name}")
    result = asr_pipeline(str(audio_path))

    transcription = {
        "text": result["text"].strip(),
        "source": str(audio_path),
    }

    print(f"[STT] Transcription terminée : \"{transcription['text']}\"")
    return transcription


def save_transcription(transcription: dict, output_path: str = "transcription.json") -> None:
    """
    Sauvegarde la transcription dans un fichier JSON.

    Args:
        transcription (dict): Résultat retourné par `transcribe_audio`.
        output_path (str): Chemin du fichier de sortie JSON.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(transcription, f, ensure_ascii=False, indent=2)
    print(f"[STT] Transcription sauvegardée dans : {output_path}")


if __name__ == "__main__":
    # Exemple d'utilisation standalone
    import sys

    if len(sys.argv) < 2:
        print("Usage : python stt.py <chemin_audio>")
        sys.exit(1)

    result = transcribe_audio(sys.argv[1])
    save_transcription(result)
    print(f"\nTexte transcrit :\n{result['text']}")