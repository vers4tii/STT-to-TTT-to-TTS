"""
Module TTT (Text-to-Text)
--------------------------
Génère une réponse textuelle à partir d'un texte d'entrée,
en utilisant un modèle de langage (LLM) local via HuggingFace.

Modèle utilisé : TinyLlama/TinyLlama-1.1B-Chat-v1.0
  - Modèle léger (~600 Mo), idéal pour les machines sans GPU puissant
  - Fonctionne entièrement en local
  - Pour un modèle plus puissant : remplacer par "mistralai/Mistral-7B-Instruct-v0.2"
    (nécessite ~14 Go de RAM / GPU)
"""

from transformers import pipeline


# Prompt système définissant le comportement du modèle
SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Answer the user's question clearly and concisely in the same language as the input."
)


def generate_response(text: str, max_new_tokens: int = 256) -> str:
    """
    Génère une réponse textuelle à partir d'un texte d'entrée.

    Args:
        text (str): Le texte d'entrée (question, phrase, etc.)
        max_new_tokens (int): Nombre maximum de tokens à générer. Par défaut 256.

    Returns:
        str: Le texte généré par le modèle.
    """
    print(f"[TTT] Chargement du modèle LLM...")
    # Pipeline de génération de texte (text-generation)
    llm_pipeline = pipeline(
        task="text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_new_tokens=max_new_tokens,
        do_sample=True,       # Active l'échantillonnage pour des réponses variées
        temperature=0.7,      # Contrôle la créativité (0 = déterministe, 1 = très créatif)
        top_p=0.9,            # Nucleus sampling : conserve les tokens les plus probables
    )

    # Formatage du prompt au format "chat" attendu par TinyLlama
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]

    print(f"[TTT] Génération de la réponse pour : \"{text[:80]}{'...' if len(text) > 80 else ''}\"")

    # Application du template de conversation du modèle
    prompt = llm_pipeline.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    outputs = llm_pipeline(prompt)

    # Extraction du texte généré (après le prompt d'entrée)
    full_output = outputs[0]["generated_text"]
    # On ne conserve que la partie générée par le modèle (après le prompt)
    response = full_output[len(prompt):].strip()

    print(f"[TTT] Réponse générée : \"{response[:100]}{'...' if len(response) > 100 else ''}\"")
    return response


def save_response(input_text: str, response: str, output_path: str = "response.txt") -> None:
    """
    Sauvegarde l'entrée et la réponse générée dans un fichier texte.

    Args:
        input_text (str): Le texte d'entrée original.
        response (str): La réponse générée par le LLM.
        output_path (str): Chemin du fichier de sortie.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"=== ENTRÉE ===\n{input_text}\n\n")
        f.write(f"=== RÉPONSE ===\n{response}\n")
    print(f"[TTT] Réponse sauvegardée dans : {output_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage : python ttt.py \"<texte d'entrée>\"")
        sys.exit(1)

    input_text = " ".join(sys.argv[1:])
    response = generate_response(input_text)
    save_response(input_text, response)
    print(f"\nRéponse générée :\n{response}")