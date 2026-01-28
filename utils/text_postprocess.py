import re
import torch


def clean_ar_text(text):
    """Clean a single AR-decoded text by removing repetitions and fixing punctuation."""
    # Step 1: Fix character-level repetitions in contractions
    text = re.sub(r"(['\w]{1,3})\1{2,}", r'\1', text)
    text = re.sub(r"('t)'t+", r'\1', text)
    text = re.sub(r"('s)'s+", r'\1', text)
    text = re.sub(r"('re)'re+", r'\1', text)
    text = re.sub(r"('ve)'ve+", r'\1', text)
    text = re.sub(r"('ll)'ll+", r'\1', text)
    text = re.sub(r"('d)'d+", r'\1', text)

    # Step 2: Repeated punctuation
    text = re.sub(r'([.!?,;:\-])\1{1,}', r'\1', text)
    text = re.sub(r'([.!?,;:\-])\s+(\1\s*)+', r'\1', text)

    # Step 3: Remove consecutive duplicate words
    words = text.split()
    cleaned_words = []
    prev_word_clean = None
    recent_words = []
    window_size = 10

    for word in words:
        word_clean = re.sub(r'[^\w\s]', '', word.lower())
        if word_clean == '' and word.strip() not in '.,!?;:':
            continue
        if word_clean == prev_word_clean and word_clean != '':
            continue
        skip_word = False
        if word_clean != '':
            for recent_word in recent_words[-window_size:]:
                if word_clean == recent_word:
                    skip_word = True
                    break
                if len(word_clean) >= 3 and len(recent_word) >= 3:
                    if word_clean[:3] == recent_word[:3]:
                        skip_word = True
                        break
        if not skip_word:
            cleaned_words.append(word)
            if word_clean != '':
                prev_word_clean = word_clean
                recent_words.append(word_clean)

    cleaned_text = ' '.join(cleaned_words)

    # Step 4: N-gram dedup (iterative)
    for _ in range(5):
        before = cleaned_text
        cleaned_text = re.sub(r'\b(\w+)(\s+\1\b)+', r'\1', cleaned_text, flags=re.IGNORECASE)

        words_temp = cleaned_text.split()
        if len(words_temp) > 3:
            seen_phrases = {}
            filtered_indices = set(range(len(words_temp)))
            for i in range(len(words_temp) - 1):
                w1 = re.sub(r'[^\w]', '', words_temp[i].lower())
                w2 = re.sub(r'[^\w]', '', words_temp[i + 1].lower())
                if w1 and w2:
                    phrase = f"{w1} {w2}"
                    if phrase in seen_phrases and seen_phrases[phrase] < i - 3:
                        filtered_indices.discard(i)
                        filtered_indices.discard(i + 1)
                    elif phrase not in seen_phrases:
                        seen_phrases[phrase] = i
            if len(filtered_indices) < len(words_temp):
                words_temp = [words_temp[i] for i in sorted(filtered_indices)]
                cleaned_text = ' '.join(words_temp)

        if before == cleaned_text:
            break

    # Step 5: Whitespace cleanup
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
    cleaned_text = re.sub(r'\s+([.!?,;:])', r'\1', cleaned_text)
    return cleaned_text.strip()


def clean_ar_texts(texts):
    """Clean a list of AR-decoded texts."""
    return [clean_ar_text(t) for t in texts]


def gpt2_refine_texts(nar_texts, gpt2_model, gpt2_tokenizer, device,
                      max_new_tokens=10, temperature=0.7, top_p=0.9, top_k=50):
    """Use GPT2 to refine NAR-decoded texts via short continuation."""
    refined = []
    with torch.no_grad():
        for text in nar_texts:
            input_ids = gpt2_tokenizer.encode(text, return_tensors='pt').to(device)
            output_ids = gpt2_model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                pad_token_id=gpt2_tokenizer.eos_token_id,
                eos_token_id=gpt2_tokenizer.eos_token_id,
            )
            refined.append(gpt2_tokenizer.decode(output_ids[0], skip_special_tokens=True))
    return refined
