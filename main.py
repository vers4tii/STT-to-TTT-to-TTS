"""
Pipeline principal : Audio → Texte → LLM → Audio
--------------------------------------------------
Ce script orchestre les trois étapes du projet :

    1. STT  : Transcription d'un fichier audio en texte (Whisper)
    2. TTT  : Génération d'une réponse textuelle via un LLM (TinyLlama)
    3. TTS  : Synthèse vocale du texte généré en fichier audio (gTTS)

Usage :
    python main.py <chemin_fichier_audio>

Exemple :
    python main.py mon_audio.wav
"""

import sys
import json
from pathlib import Path

# Import des trois modules du projet
from Stt import transcribe_audio, save_transcription
from Ttt import generate_response, save_response
from Tts import synthesize_speech


def run_pipeline(audio_path: str) -> None:
    """
    Exécute le pipeline complet : Audio → STT → TTT → TTS.

    Args:
        audio_path (str): Chemin vers le fichier audio d'entrée.
    """
    print("=" * 60)
    print("  PIPELINE MULTIMODAL : Audio → Texte → LLM → Audio")
    print("=" * 60)

    # -------------------------------------------------------
    # ÉTAPE 1 : Speech-to-Text (STT)
    # Transcription du fichier audio en texte via Whisper
    # -------------------------------------------------------
    print("\n📢 ÉTAPE 1 — Speech-to-Text (STT)")
    print("-" * 40)

    transcription = transcribe_audio(audio_path, language="french")
    save_transcription(transcription, output_path="transcription.json")

    transcribed_text = transcription["text"]
    print(f"\n✅ Texte transcrit :\n   {transcribed_text}\n")

    # -------------------------------------------------------
    # ÉTAPE 2 : Text-to-Text (TTT)
    # Génération d'une réponse via le LLM local
    # -------------------------------------------------------
    print("\n🤖 ÉTAPE 2 — Text-to-Text / LLM (TTT)")
    print("-" * 40)

    llm_response = generate_response(transcribed_text)
    save_response(transcribed_text, llm_response, output_path="response.txt")

    print(f"\n✅ Réponse du LLM :\n   {llm_response}\n")

    # -------------------------------------------------------
    # ÉTAPE 3 : Text-to-Speech (TTS)
    # Synthèse vocale de la réponse générée
    # -------------------------------------------------------
    print("\n🔊 ÉTAPE 3 — Text-to-Speech (TTS)")
    print("-" * 40)

    output_audio = "output_response.mp3"
    synthesize_speech(llm_response, output_path=output_audio, lang="fr")

    print(f"\n✅ Fichier audio de la réponse : {output_audio}\n")

    # -------------------------------------------------------
    # Résumé final
    # -------------------------------------------------------
    print("=" * 60)
    print("  PIPELINE TERMINÉ")
    print("=" * 60)
    print(f"  Fichiers générés :")
    print(f"    📄 transcription.json  — Transcription audio → texte")
    print(f"    📄 response.txt        — Réponse du LLM")
    print(f"    🎵 {output_audio:<22} — Audio de la réponse")
    print("=" * 60)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("❌ Erreur : aucun fichier audio fourni.")
        print("   Usage : python main.py <chemin_fichier_audio>")
        print("   Exemple : python main.py mon_enregistrement.wav")
        sys.exit(1)

    audio_file = sys.argv[1]

    if not Path(audio_file).exists():
        print(f"❌ Erreur : le fichier '{audio_file}' n'existe pas.")
        sys.exit(1)

    run_pipeline(audio_file)