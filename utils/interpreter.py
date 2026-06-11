import re

EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral"
]

NEGATIVE_EMOTIONS = {
    "anger", "annoyance", "disappointment", "disapproval", "disgust",
    "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness"
}

SUGGESTED_ACTIONS = {
    "nervousness": "Try a 4-7-8 breathing exercise: inhale for 4 counts, hold for 7, exhale for 8.",
    "fear":        "Ground yourself — name 5 things you can see, 4 you can touch, 3 you can hear.",
    "sadness":     "Reach out to a trusted friend, family member, or counselor today.",
    "grief":       "Allow yourself to feel. Talk to someone you trust or write in a journal.",
    "anger":       "Step away briefly. Take a walk or splash cold water on your face.",
    "annoyance":   "Take a 5-minute break from whatever is irritating you before responding.",
    "disgust":     "Identify the source and distance yourself from it temporarily.",
    "disapproval": "Express your concerns calmly through writing before speaking.",
    "disappointment": "Reframe: what can you learn or do differently from this experience?",
    "embarrassment": "Remember — everyone makes mistakes. Be kind to yourself.",
    "remorse":     "Apologize if needed, make amends, then forgive yourself and move forward.",
    "confusion":   "Break the problem into smaller parts. Ask for help — that's strength, not weakness.",
    "curiosity":   "Channel that energy into research or asking a professor or peer.",
    "excitement":  "Use that energy wisely — plan and prioritize your tasks.",
    "amusement":   "Great! Share the joy with someone around you.",
    "admiration":  "Use that inspiration to fuel your own goals.",
    "approval":    "You're doing well. Keep going!",
    "caring":      "Your empathy is a strength — make sure you also care for yourself.",
    "desire":      "Channel your desires into clear, achievable goals.",
    "gratitude":   "Write down three things you're grateful for today.",
    "joy":         "Celebrate your wins, no matter how small!",
    "love":        "Nurture your relationships — they are a source of strength.",
    "optimism":    "Your positive outlook will carry you far. Keep it up!",
    "pride":       "Acknowledge your achievement — you earned it.",
    "realization": "Use your new insight to make a meaningful change.",
    "relief":      "Take a moment to breathe and appreciate this relief.",
    "surprise":    "Give yourself time to process before reacting.",
    "neutral":     "Check in with yourself — how are you really feeling right now?"
}

TRIGGER_KEYWORDS = {
    "deadlines":    ["deadline", "due", "submit", "submission", "late", "overdue", "pending"],
    "lack of sleep":["sleep", "sleepy", "tired", "exhausted", "rest", "insomnia", "awake", "nap"],
    "exams":        ["exam", "test", "quiz", "finals", "midterm", "review", "study", "studying"],
    "conflict":     ["fight", "argument", "conflict", "disagree", "tension", "angry at", "problem with"],
    "loneliness":   ["alone", "lonely", "isolated", "no one", "nobody", "friendless", "left out"],
    "overwhelm":    ["too much", "overwhelm", "can't handle", "everything", "all at once", "piling"],
    "academic pressure": ["grade", "gpa", "fail", "failing", "professor", "class", "school", "college"],
}

KEYWORDS_BY_EMOTION = {
    "nervousness": ["nervous", "anxious", "anxiety", "worried", "worry", "panic", "scared"],
    "sadness":     ["sad", "cry", "crying", "depressed", "unhappy", "hopeless", "down"],
    "anger":       ["angry", "mad", "furious", "rage", "hate", "frustrat"],
    "fear":        ["afraid", "fear", "terrified", "dread", "horror", "scared"],
    "grief":       ["grief", "loss", "lost", "miss", "missing", "mourn"],
    "joy":         ["happy", "joy", "great", "wonderful", "amazing", "excited"],
    "exhaustion":  ["tired", "exhaust", "drain", "burnout", "worn out", "fatigue"],
}

def get_stress_severity(stress_label, stress_score):
    if stress_label == 0:
        if stress_score < 0.6:
            return "Low"
        else:
            return "Moderate"
    else:
        if stress_score >= 0.85:
            return "Severe"
        elif stress_score >= 0.65:
            return "High"
        else:
            return "Moderate"

def detect_triggers(text):
    text_lower = text.lower()
    found = []
    for trigger, keywords in TRIGGER_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                found.append(trigger)
                break
    return list(set(found))

def highlight_keywords(text):
    text_lower = text.lower()
    found = []
    for emotion, keywords in KEYWORDS_BY_EMOTION.items():
        for kw in keywords:
            if kw in text_lower:
                # Find the actual word in original text
                pattern = re.compile(re.escape(kw), re.IGNORECASE)
                matches = pattern.findall(text)
                for m in matches:
                    if m not in found:
                        found.append(m)
    return found

def get_smart_summary(stress_label, severity, emotion_label):
    if severity == "Severe":
        return "You appear to be in a state of significant mental and emotional distress. Your well-being matters — please don't face this alone."
    elif severity == "High" and emotion_label in NEGATIVE_EMOTIONS:
        return "You may be mentally overwhelmed from academic or personal pressure. It's okay to ask for help."
    elif severity == "High":
        return "You're carrying a heavy load right now. Even if you're managing, make sure to take care of yourself."
    elif severity == "Moderate" and emotion_label in NEGATIVE_EMOTIONS:
        return "You're experiencing some emotional difficulty alongside moderate stress. Take it one step at a time."
    elif severity == "Moderate":
        return "Your stress is at a manageable level, but watch out for signs of burnout."
    else:
        if emotion_label in ["joy", "excitement", "gratitude", "optimism", "relief"]:
            return "You seem to be in a good place emotionally. Keep nurturing those positive habits!"
        return "You appear relatively stable right now. Stay mindful of your mental health."

def interpret(stress_label, stress_score, emotion_label, emotion_score, top_emotions, text):
    severity   = get_stress_severity(stress_label, stress_score)
    summary    = get_smart_summary(stress_label, severity, emotion_label)
    suggestion = SUGGESTED_ACTIONS.get(emotion_label, "Take a moment to breathe and reflect on what you need right now.")
    triggers   = detect_triggers(text)
    keywords   = highlight_keywords(text)

    stress_level_label = "Stressed" if stress_label == 1 else "Not Stressed"

    # Emotion blend: top 3 emotions as percentages
# top_emotions is a list of (emotion_name, score) tuples
    top_emotions = [(e if isinstance(e, str) else e[0], s if not isinstance(s, tuple) else s[0]) 
                    for e, s in (t if isinstance(t, tuple) and len(t)==2 else (t,0) for t in top_emotions)]
    total = sum(s for _, s in top_emotions)
    blend = [
        {"emotion": e, "percent": round((s / total) * 100, 1)}
        for e, s in top_emotions
    ] if total > 0 else []

    return {
        "stress_level":      stress_level_label,
        "stress_confidence": round(stress_score * 100, 1),
        "stress_severity":   severity,
        "emotion":           emotion_label,
        "emotion_confidence": round(emotion_score * 100, 1),
        "top_emotions":      blend,
        "summary":           summary,
        "suggestion":        suggestion,
        "triggers":          triggers,
        "keywords":          keywords,
    }