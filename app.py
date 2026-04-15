import streamlit as st
import pandas as pd
import pickle
import random
import time
import re

# --- 1. SETTINGS & MODELS ---
st.set_page_config(page_title="MindCare AI Pro", page_icon="🧠", layout="centered")

@st.cache_resource
def load_all_engines():
    with open('emotion_model.pkl', 'rb') as f: em_mod = pickle.load(f)
    with open('emotion_vectorizer.pkl', 'rb') as f: em_vec = pickle.load(f)
    with open('risk_model.pkl', 'rb') as f: risk_mod = pickle.load(f)
    with open('le_gender.pkl', 'rb') as f: le_gen = pickle.load(f)
    with open('le_employ.pkl', 'rb') as f: le_emp = pickle.load(f)
    return em_mod, em_vec, risk_mod, le_gen, le_emp

models = load_all_engines()

# --- 2. UTILS ---
def stream_text(text):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.04)

def get_risk_style(risk_text):
    colors = {"LOW": "#28a745", "MILD": "#ffc107", "SEVERE": "#dc3545"}
    color = colors.get(risk_text, "#ffffff")
    return f"<h1 style='color: {color}; text-align: center; font-size: 42px;'>Your Risk Level: {risk_text}</h1>"

# --- 2B. LIFESTYLE KEYWORD SCORING ---
# These keyword banks map natural language to approximate scores
# so the model still receives numbers without asking for ratings directly.

def extract_sleep_score(text):
    t = text.lower()
    # Very low sleep signals
    if any(w in t for w in ['barely sleep', 'no sleep', 'cant sleep', "can't sleep", 'sleepless',
                             'awake all night', 'up all night', '2 hours', '3 hours', 'two hours',
                             'three hours', 'very little sleep', 'hardly sleep', 'almost no sleep']):
        return 3.0
    # Low sleep signals
    if any(w in t for w in ['4 hours', 'four hours', '5 hours', 'five hours', 'not enough sleep',
                             'poor sleep', 'bad sleep', 'restless night', 'keep waking', 'wake up often',
                             'trouble sleeping', 'hard to sleep', 'difficult to sleep', 'light sleeper',
                             'toss and turn', 'never refreshed', 'tired when i wake']):
        return 5.0
    # Decent sleep signals
    if any(w in t for w in ['6 hours', 'six hours', 'okay sleep', 'decent sleep', 'not bad sleep',
                             'average sleep', 'sometimes wake', 'okay rest', 'manageable']):
        return 6.5
    # Good sleep signals
    if any(w in t for w in ['7 hours', 'seven hours', '8 hours', 'eight hours', 'sleep well',
                             'good sleep', 'great sleep', 'deep sleep', 'wake up fresh',
                             'well rested', 'refreshed', 'full night', 'sleep fine']):
        return 8.0
    # Default neutral
    return 6.0

def extract_stress_score(text):
    t = text.lower()
    # Very high stress
    if any(w in t for w in ['extremely stressed', 'breaking point', 'cannot cope', "can't cope",
                             'falling apart', 'too much', 'unbearable', 'completely overwhelmed',
                             'losing my mind', 'burnout', 'burnt out', 'at my limit', 'no way out',
                             'drowning in work', 'suffocating', 'paralyzed', 'cannot function']):
        return 9.0
    # High stress
    if any(w in t for w in ['very stressed', 'a lot of pressure', 'very anxious', 'heavily stressed',
                             'so much to do', 'endless work', 'non stop', 'barely managing',
                             'really struggling', 'hard to keep up', 'swamped', 'overwhelmed',
                             'no time for myself', 'piling up', 'constant pressure']):
        return 7.5
    # Moderate stress
    if any(w in t for w in ['stressed', 'some pressure', 'a bit anxious', 'moderately stressed',
                             'manageable stress', 'some anxiety', 'hectic', 'busy', 'tough week',
                             'bit overwhelming', 'little stressed', 'somewhat stressed']):
        return 5.5
    # Low stress
    if any(w in t for w in ['not stressed', 'calm', 'relaxed', 'doing fine', 'no pressure',
                             'very little stress', 'stress free', 'peaceful', 'going smoothly',
                             'all good', 'comfortable', 'manageable', 'no worries']):
        return 2.5
    return 5.0

def extract_support_score(text):
    t = text.lower()
    # Very low support
    if any(w in t for w in ['completely alone', 'no one', 'nobody', 'no friends', 'isolated',
                             'no support', 'all by myself', 'no one cares', 'feel invisible',
                             'abandoned', 'cut off', 'no family', 'no one to talk to']):
        return 1.5
    # Low support
    if any(w in t for w in ['not many people', 'very few', 'mostly alone', 'little support',
                             'dont really have', "don't really have", 'rarely talk to anyone',
                             'feel lonely', 'lonely', 'not close to anyone', 'drift apart']):
        return 3.5
    # Moderate support
    if any(w in t for w in ['some friends', 'a few people', 'family sometimes', 'occasionally talk',
                             'somewhat supported', 'not always there', 'mixed support',
                             'not very close', 'sort of', 'kind of supported', 'here and there']):
        return 5.5
    # Good support
    if any(w in t for w in ['good support', 'have friends', 'close friends', 'family is there',
                             'always there', 'people i trust', 'strong support', 'great support',
                             'feel supported', 'very supported', 'never alone', 'loved ones',
                             'my friends help', 'family helps']):
        return 8.5
    return 5.0

# Conversational follow-up question bank
# Each key is a lifestyle topic, each value has an opening question
# and follow-up questions triggered by keywords in the user's answer.

LIFESTYLE_OPENERS = {
    "sleep": [
        "Let's talk about your rest. How have you been sleeping lately — do you feel like you're getting enough?",
        "I'd like to understand your routine a bit better. How has your sleep been recently?",
        "Rest is such a big part of wellbeing. Can you tell me a little about how you've been sleeping?"
    ],
    "stress": [
        "How has your day-to-day life been feeling lately — do things feel manageable or is it starting to pile up?",
        "I want to understand the weight you're carrying. How has the pressure of daily life been feeling for you?",
        "Tell me a little about your workload or daily responsibilities — are you finding it easy to keep up or is it overwhelming?"
    ],
    "support": [
        "How connected do you feel to the people around you — do you have someone you can really talk to when things get tough?",
        "When things get heavy, do you feel like there are people in your life you can lean on?",
        "Tell me about your social life a little — do you feel like you have a strong support system around you?"
    ]
}

LIFESTYLE_FOLLOWUPS = {
    "sleep": [
        "That's helpful to know. Is the difficulty more about falling asleep, staying asleep, or just not having enough hours?",
        "I see. Does the way you sleep affect how you feel when you wake up — do you feel rested or still tired?",
        "Interesting. Has this been the case for a while, or is it something that's changed recently?"
    ],
    "stress": [
        "I can understand that. Is this pressure coming more from your work or studies, or is it more personal things weighing on you?",
        "That makes sense. Do you feel like you have any time in the day to truly switch off and decompress?",
        "I hear you. When things feel like they're piling up, what does that usually look like for you — do you shut down, keep pushing, or something else?"
    ],
    "support": [
        "I appreciate you sharing that. Is there a particular person in your life you feel most comfortable opening up to?",
        "That's good to know. Do you feel like the people around you actually understand what you're going through?",
        "I see. Has that support always been there, or has it changed recently for you?"
    ]
}

# --- 3. SESSION STATE ---
if "step" not in st.session_state:
    st.session_state.step = "welcome"
    st.session_state.messages = []
    st.session_state.user_data = {}
    st.session_state.questions_order = ["sleep", "stress", "support"]
    random.shuffle(st.session_state.questions_order)
    st.session_state.q_idx = 0
    # Tracks whether we asked a follow-up for the current topic
    st.session_state.followup_asked = False
    # Stores combined text per topic for richer scoring
    st.session_state.topic_text = {"sleep": "", "stress": "", "support": ""}
    intro = "Hello, I'm MindCare AI. I'm here to help you reflect on your well-being. To start, could you tell me your **Age**, **Gender**, and **Employment status**?"
    st.session_state.messages.append({"role": "assistant", "content": intro})

# --- 4. MAIN UI ---
st.title("🧠 MindCare AI")
st.markdown("---")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- 5. CHAT LOGIC ---
if st.session_state.step != "ready_for_report":
    if prompt := st.chat_input("Share your thoughts here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.rerun()

if st.session_state.messages and st.session_state.messages[-1]["role"] == "user" and st.session_state.step != "ready_for_report":
    with st.chat_message("assistant"):
        last_user_msg = st.session_state.messages[-1]["content"]
        bot_reply = ""

        if st.session_state.step == "welcome":
            if len(last_user_msg.split()) < 2:
                bot_reply = "I'd love to know a bit more than that! Could you please share your age and background so I can personalize this for you?"
            else:
                st.session_state.user_data['gender'] = "Male" if "male" in last_user_msg.lower() else "Female" if "female" in last_user_msg.lower() else "Other"
                st.session_state.user_data['employment'] = "Student" if "student" in last_user_msg.lower() else "Employed"
                st.session_state.user_data['age'] = 21
                bot_reply = "It's a pleasure to meet you. Now, tell me — how have you been feeling in your heart and mind lately?"
                st.session_state.step = "nlp_feeling"

        elif st.session_state.step == "nlp_feeling":
            clean_input = last_user_msg.lower().strip()

            # --- VALIDATION GATE ---
            generic_fillers = ['good', 'ok', 'okay', 'fine', 'nice', 'nothing', 'soso', 'avg', 'average', 'not bad', 'doing well', 'doing ok']
            if len(clean_input.split()) < 4 or clean_input in generic_fillers:
                bot_reply = "I'd really like to support you better, but I need a little more detail to understand your context. Could you describe your current headspace or what's been on your mind lately in a few more words?"
            else:
                # --- TRIGGERS ---
                anxiety_triggers = [
                    'anxious', 'worried', 'panic', 'nervous', 'scared', 'stress', 'workload', 'pressure',
                    'overwhelmed', 'burnt out', 'restless', "can't think properly", 'foggy', 'tense',
                    'uneasy', 'apprehensive', 'jittery', 'on edge', 'shaking', 'heart racing', 'drowning',
                    'suffocating', 'deadline', 'exams', 'burdened', 'heavy', 'tightness', 'paralyzed',
                    'overthinking', 'racing thoughts', 'fidgety', 'unsettled', 'fretful', 'agitated'
                ]
                anger_triggers = [
                    'angry', 'furious', 'irritated', 'annoyed', 'mad', 'frustrated', 'hateful', 'pissed',
                    'fed up', 'agitated', 'resentful', 'bitter', 'enraged', 'incensed', 'seething',
                    'cross', 'grumpy', 'hostile', 'offended', 'outraged', 'short-tempered', 'snappy'
                ]
                sad_triggers = [
                    'sad', 'down', 'unhappy', 'lonely', 'depressed', 'crying', 'hopeless', 'not well',
                    'miserable', 'gloomy', 'heartbroken', 'sorrow', 'empty', 'numb', 'worthless',
                    'exhausted', 'unmotivated', 'drained', 'heavy-hearted', 'melancholy', 'devastated',
                    'grief', 'weeping', 'low', 'blue', 'dejected', 'despair', 'forlorn', 'bleak', 'dark'
                ]
                fear_triggers = [
                    'afraid', 'terrified', 'frightened', 'threatened', 'insecure', 'uncertain', 'shaking',
                    'burden', 'vulnerable', 'exposed', 'unsafe', 'panicked', 'alarmed', 'dread',
                    'horrified', 'petrified', 'wary', 'distrustful', 'doubt', 'self-doubt', 'inferior',
                    'fragile', 'unstable', 'abandoned', 'rejected', 'judged'
                ]

                # --- NLP PREDICTION ---
                em_v = models[1].transform([last_user_msg])
                predicted_emotion = models[0].predict(em_v)[0]

                # --- HYBRID CLASSIFICATION LOGIC ---
                if any(word in clean_input for word in anxiety_triggers):
                    st.session_state.user_data['emotion'] = "anxiety"
                    bot_reply = "I can hear the worry in your words. Feeling overwhelmed or anxious is incredibly draining, but I'm here to walk through this with you. "
                elif any(word in clean_input for word in anger_triggers):
                    st.session_state.user_data['emotion'] = "anger"
                    bot_reply = "It sounds like you're dealing with a lot of frustration right now. It's completely valid to feel angry when things aren't going right. "
                elif any(word in clean_input for word in fear_triggers):
                    st.session_state.user_data['emotion'] = "fear"
                    bot_reply = "It sounds like you're feeling quite unsettled or afraid. Uncertainty can be very heavy to carry alone. "
                elif any(word in clean_input for word in sad_triggers):
                    st.session_state.user_data['emotion'] = "sadness"
                    bot_reply = "I'm so sorry you're feeling this way. Please know that it's okay to sit with these feelings; you don't have to rush through them. "
                else:
                    st.session_state.user_data['emotion'] = predicted_emotion
                    responses = {
                        "joy": "It's wonderful to hear you're in such a positive headspace! ",
                        "neutral": "Thank you for sharing that with me. It helps me understand your context better. "
                    }
                    bot_reply = responses.get(predicted_emotion, "I hear you, and I appreciate you opening up to me. ")

                # Transition: ask first lifestyle opener
                first_q = st.session_state.questions_order[0]
                bot_reply += random.choice(LIFESTYLE_OPENERS[first_q])
                st.session_state.step = "lifestyle"
                st.session_state.q_idx = 0
                st.session_state.followup_asked = False

        # -------------------------------------------------------
        # LIFESTYLE SECTION — fully conversational, no ratings
        # -------------------------------------------------------
        elif st.session_state.step == "lifestyle":
            current_topic = st.session_state.questions_order[st.session_state.q_idx]

            # Accumulate what the user said about this topic
            st.session_state.topic_text[current_topic] += " " + last_user_msg

            if not st.session_state.followup_asked:
                # Ask one follow-up question for this topic before moving on
                bot_reply = random.choice(LIFESTYLE_FOLLOWUPS[current_topic])
                st.session_state.followup_asked = True
            else:
                # We have both the opener answer and the follow-up answer
                # — enough text to score this topic. Move to the next topic.
                combined_text = st.session_state.topic_text[current_topic]

                if current_topic == "sleep":
                    st.session_state.user_data['sleep'] = extract_sleep_score(combined_text)
                elif current_topic == "stress":
                    st.session_state.user_data['stress'] = extract_stress_score(combined_text)
                elif current_topic == "support":
                    st.session_state.user_data['support'] = extract_support_score(combined_text)

                st.session_state.q_idx += 1
                st.session_state.followup_asked = False

                if st.session_state.q_idx < len(st.session_state.questions_order):
                    next_topic = st.session_state.questions_order[st.session_state.q_idx]
                    # Smooth transition between topics
                    transitions = [
                        "I appreciate you sharing that. Let me ask you about something else. ",
                        "That gives me a clearer picture. Moving on — ",
                        "Thank you for being open about that. On another note — ",
                        "That's really helpful context. I'd also like to understand — "
                    ]
                    bot_reply = random.choice(transitions) + random.choice(LIFESTYLE_OPENERS[next_topic])
                else:
                    bot_reply = "Is there anything else you'd like to share before I generate your report?"
                    st.session_state.step = "final_share"

        elif st.session_state.step == "final_share":
            if "nothing" in last_user_msg.lower() or "no" in last_user_msg.lower():
                bot_reply = "Got it. I'm preparing your report now..."
            else:
                bot_reply = "Thank you for sharing that extra context. Let's see your results."
            st.session_state.step = "ready_for_report"

        st.write_stream(stream_text(bot_reply))
        st.session_state.messages.append({"role": "assistant", "content": bot_reply})
        if st.session_state.step == "ready_for_report":
            time.sleep(1)
            st.rerun()

# --- 6. FINAL REPORT ---
if st.session_state.step == "ready_for_report":
    st.markdown("---")
    st.header("📋 Your Personal Wellness Reflection")
    data = st.session_state.user_data

    # Pre-processing for the model
    gen_enc = models[3].transform([data['gender']])[0]
    emp_enc = models[4].transform([data['employment']])[0]
    
    # We ensure defaults are set if something was missed
    sleep_val = data.get('sleep', 6.0)
    stress_val = data.get('stress', 5.0)
    support_val = data.get('support', 5.0)

    input_df = pd.DataFrame([[data['age'], gen_enc, emp_enc, sleep_val, stress_val, support_val]],
                            columns=['age', 'gender', 'employment_status', 'sleep_hours', 'work_stress_level', 'social_support_score'])

    # 1. Get the base prediction from Random Forest
    risk_idx = models[2].predict(input_df)[0]
    
    # 2. SEVERITY BIAS LAYER (The "Safety Net")
    # If stress is very high or support is very low, we force the risk up regardless of the model
    if stress_val >= 8.5 or (data['emotion'] in ['anxiety', 'sadness'] and stress_val > 7.0):
        if risk_idx < 2: # If model said LOW or MILD, up it to SEVERE or MILD
            risk_idx += 1 
            
    if support_val <= 2.0 and risk_idx == 0:
        risk_idx = 1 # Force LOW to MILD if they are isolated

    # Final Label Mapping
    risk_label = {0: "LOW", 1: "MILD", 2: "SEVERE"}[min(risk_idx, 2)] # Ensure index doesn't exceed 2
    
    st.markdown(get_risk_style(risk_label), unsafe_allow_html=True)

    # --- RECOMMENDATION ENGINE (KEEPING YOUR LOGIC) ---
    openers = [
        f"Looking at your current state, it's clear that {data['emotion'].upper()} is playing a major role in your life.",
        f"I've analyzed your responses, and I can see how {data['emotion'].upper()} is impacting your headspace.",
        f"It seems that {data['emotion'].upper()} is a significant factor in your current wellness journey.",
        f"Your reflections suggest that {data['emotion'].upper()} is something you've been carrying quite heavily lately."
    ]
    
    # Add a specific warning if the result was changed by the bias layer
    if risk_label == "SEVERE":
        lifestyle_advice = ["Please prioritize immediate rest and consider reaching out to a professional."]
        connection_advice = ["Connecting with a crisis helpline or a trusted doctor is highly recommended today."]
    else:
        lifestyle_advice = [
            "Since your sleep is inconsistent, try a 'Digital Sunset'—no blue light 45 minutes before bed.",
            "Your stress levels suggest you might benefit from 'Box Breathing' (4s inhale, 4s hold, 4s exhale).",
            "To combat this pressure, try the 5-4-3-2-1 grounding technique.",
            "Consider 'Micro-scheduling' your day to include 10-minute breaks."
        ]
        connection_advice = [
            "Don't hesitate to lean on your support system.",
            "Reaching out to a trusted mentor could provide a fresh perspective.",
            "Sometimes just texting a friend 'I'm having a tough day' is the best first step."
        ]

    reflection_text = f"{random.choice(openers)} {random.choice(lifestyle_advice)} {random.choice(connection_advice)} You have the resilience to navigate this."
    st.info(reflection_text)

    st.write("---")
    if st.button("🔄 Start New Assessment", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()