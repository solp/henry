import tiktoken

# tiktoken es específico de OpenAI — no tokeniza igual que Claude o Gemini,
# cada proveedor usa su propio tokenizer internamente.
enc = tiktoken.get_encoding("o200k_base")  # encoding de gpt-4o / gpt-4o-mini / gpt-4.1

texto_en = "The payment failed at checkout."
texto_es = "El pago falló en el checkout."

print("Inglés (OpenAI):", len(enc.encode(texto_en)), "tokens")
print("Español (OpenAI):", len(enc.encode(texto_es)), "tokens")