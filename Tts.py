"""
Module TTS (Text-to-Speech)
-----------------------------
Convertit un texte en fichier audio à l'aide de gTTS (Google Text-to-Speech),
une bibliothèque légère et simple d'utilisation fonctionnant hors ligne (après premier téléchargement).

Bibliothèque utilisée : gTTS
  - Légère et facile à installer : `pip install gTTS`
  - Supporte le français et de nombreuses autres langues
  - Génère des fichiers MP3

Alternative locale plus avancée (sans connexion internet, qualité supérieure) :
  - Utiliser `TTS` (Coqui TTS) : `pip install TTS`
  - Voir la fonction `synthesize_with_coqui()` ci-dessous
"""

from pathlib import Path
from gtts import gTTS


def synthesize_speech(text: str, output_path: str = "output.mp3", lang: str = "fr") -> str:
    """
    Convertit un texte en audio et le sauvegarde dans un fichier MP3.

    Utilise gTTS (Google Text-to-Speech).

    Args:
        text (str): Le texte à convertir en audio.
        output_path (str): Chemin du fichier audio de sortie (.mp3). Par défaut "output.mp3".
        lang (str): Code de langue pour la synthèse vocale (ex: "fr", "en"). Par défaut "fr".

    Returns:
        str: Chemin absolu du fichier audio généré.

    Raises:
        ValueError: Si le texte fourni est vide.
    """
    if not text or not text.strip():
        raise ValueError("Le texte fourni est vide. Impossible de synthétiser.")

    print(f"[TTS] Synthèse vocale du texte : \"{text[:80]}{'...' if len(text) > 80 else ''}\"")

    # Création de l'objet gTTS avec la langue spécifiée
    tts = gTTS(text=text, lang=lang, slow=False)

    output_path = str(Path(output_path))
    tts.save(output_path)

    print(f"[TTS] Fichier audio sauvegardé : {output_path}")
    return output_path


def synthesize_with_coqui(text: str, output_path: str = "output_coqui.wav") -> str:
    """
    Alternative 100% locale : synthèse vocale via Coqui TTS.

    Nécessite : `pip install TTS`
    Modèle utilisé : tts_models/fr/css10/vits (français, local, haute qualité)

    Args:
        text (str): Le texte à convertir en audio.
        output_path (str): Chemin du fichier audio de sortie (.wav).

    Returns:
        str: Chemin absolu du fichier audio généré.
    """
    try:
        from TTS.api import TTS as CoquiTTS
    except ImportError:
        raise ImportError(
            "Coqui TTS n'est pas installé. Exécutez : pip install TTS"
        )

    print(f"[TTS-Coqui] Chargement du modèle Coqui TTS...")
    # Modèle VITS entraîné sur le corpus CSS10 en français
    tts_model = CoquiTTS(model_name="tts_models/fr/css10/vits", progress_bar=True)

    print(f"[TTS-Coqui] Synthèse du texte...")
    tts_model.tts_to_file(text=text, file_path=output_path)

    print(f"[TTS-Coqui] Fichier audio sauvegardé : {output_path}")
    return output_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python tts.py \"<texte à synthétiser>\" [chemin_sortie.mp3]")
        sys.exit(1)

    text_input = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "output.mp3"

    result_path = synthesize_speech(text_input, output_path=out)
    print(f"\nFichier audio généré : {result_path}")