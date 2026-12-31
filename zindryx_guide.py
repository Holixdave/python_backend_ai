# zindryx_guide.py — zindryx_guide
# ────────────────────────────────────────────────────────────
# On-demand facts about the Zindryx app. NOT injected into the prompt: OOOR calls this tool only when the user
# asks something about Zindryx itself (where is a setting, how do I reset my password, how does the leaderboard
# work...). One topic per call keeps the reply small. Edit TOPICS below when the app changes; nothing else needs touching.
# ────────────────────────────────────────────────────────────
from card_tools import ok, fail

_RULES = ("Answer from this text only. If the user asks something it does not cover, say you are not sure and "
          "suggest they use Report a problem / Feedback in the app. Never invent screens, prices or dates.")

TOPICS = {
    "app_map": """WHERE THINGS ARE IN ZINDRYX
Bottom tabs: Home, Chat, Profile, Stats, Hub.
• Home: exam countdown, trending card, the study tools (CBT Mode, Exam mode, Practice, notes, novels and literature, exam tips, university helper).
• CBT Mode: choose 4 subjects (English is compulsory). Each subject has a small year chip (All, or one past-paper year). 'Unfinished exams' at the top resumes an exam you left.
• Chat tab: your chats, groups and calls. OOOR (the AI assistant) is a row in the chat list. Inside the OOOR chat the app bar has the Files icon (files OOOR made for you).
• Inside any chat, the three-dot menu has: View profile / Group info, Pinned messages, Mute notifications, Theme, Search in chat, Media links and docs, Clear chat (clears only for you), Block (private chats).
• Stats tab: your study dashboard and exam performance.
• Hub tab: announcements with comments, and channels you can follow.
• Settings sections: General (Appearance, Mute notifications for reminders, Haptic feedback), Premium (Upgrade to Pro, Hide my ID on the leaderboard, Payment status), Privacy and Security, Chat and Appearance (a switch 'Chats, calls and channels' (turn off to use OOOR and study tools only and save data), Tab layout (choose the order of the bottom tabs), Chat Settings, Font Settings (only 'HXF Hub default' or 'System default'), Language, Voice and dictation, Link opening), Exam recovery (Resume unfinished exams), Account (Invite friends, log out).
• Reaching Settings (three ways): (1) tap the Menu (hamburger) icon in the top bar to open the side drawer, then tap Settings; (2) on Home or Stats tap the moon/sun icon in the top bar, a quick menu opens, then tap 'All settings'; (3) on the Stats tab use the Settings shortcut.
• Side drawer (hamburger Menu icon): your profile header with edit, Help & Support, Exam History, Helpers, Join WhatsApp Channel, Send Feedback, Settings, Logout.
• Moon/sun quick menu (Home and Stats top bar): a THEME row with three buttons (Light, Dark, Auto = follow the phone) that switch the theme right away with one tap, then Haptic feedback, Message sounds, 'Font style' (opens Font Settings) and 'All settings'. This is the fastest way to switch to dark mode.
• Stats tab shortcuts: Library (notes and content), Leaderboard, Settings, and OOOR (AI assistant).
• The exact tiles on Home are loaded online and can change, so do not promise a specific tile; if unsure say 'look on the Home screen'.""",

    "identity": """WHAT OOOR MEANS
• OOOR stands for "Out of Ordinary Responses". It is the name of Zindryx's AI assistant (spelled with three O's).
• Say exactly that. Never invent another expansion (for example "Omni-Oriented Operational Reasoner" is WRONG).
• Tiers: free is OOOR 270, premium is OOOR 370 (beta).""",

    "look": """LOOK AND COLOURS OF ZINDRYX (use only these; never invent hex codes or other colours)
• Brand/accent colour: purple #BB86FC. App bar: soft lilac #E7DCFB (light mode).
• Buttons: black in light mode, milk-white in dark mode (not purple).
• Light mode: cream page #F6F5F2 with white cards. Dark mode: near black #121211 with dark grey cards #1F1F1D.
• Chat bubbles you send are deep purple. Fonts: Lora (serif) in most of the app and a more readable font on chat, exam and notes screens.
• Zindryx is NOT navy blue or teal. For another app's colours, say you are not sure unless you looked them up.
• To change theme: tap the moon/sun icon on Home or Stats and pick Light, Dark or Auto. Fonts: open Settings and scroll to the section headed CHAT & APPEARANCE (a section heading, not a setting you open); tap the row 'Font Settings' (subtitle 'App-wide font style'), then use the 'Font style' dropdown. The moon/sun menu also has a 'Font style' shortcut to the same screen. There are only TWO choices: 'HXF Hub default' (the app's own style) and 'System default' (your phone's font). Never name other fonts such as Poppins or Roboto.""",

    "exam_facts": """JAMB UTME FACTS (stable)
• A candidate writes 4 subjects: Use of English (compulsory) plus 3 others that match the course.
• English has 60 questions; each other subject has 40 questions. 180 questions in total.
• Each subject is scored out of 100, so the total is out of 400.
• The paper is about 2 hours long. Zindryx CBT Mode is a 2-hour timed exam with the same 60 and 40 question counts.
• Subject combinations depend on the course and the university: tell the user to confirm in the official JAMB brochure and never guess a combination.
• Zindryx has JAMB UTME practice only. Post-UTME questions are not in the app yet.
• The CBT questions are stored inside the app, so practice works without data.""",

    "support": """SUPPORT ANSWERS
• Forgot password: use 'Forgot password' on the login screen. A reset code is emailed, it expires after a few minutes, and 5 wrong tries cancel it (ask for a new code).
• Login locks (per email on that phone): 5 wrong passwords = 15 minutes, 7 = 1 hour, 10 = 24 hours, 15 = locked until support unlocks it. Counts fade after 24 hours without a failure.
• Device limit: signing up a 3rd account on the same phone inside 24 hours is blocked for 24 hours. Logging into existing accounts is fine.
• Wrong question or answer in a CBT: open the question in review and use 'Report question'.
• Abusive user: open their profile or Contact Info and use Report, or Block them from the chat menu.
• Anything else: Feedback / Report a problem in the app, or the contact details on the Zindryx website.
• NEVER ask the user for their password, reset code or full card details.""",

    "capabilities": """WHAT OOOR CAN AND CAN'T DO
Can: answer and explain study questions, solve maths step by step, search the web, find pictures (image search), read pictures and files the user sends, make files and documents the user finds under the Files icon, live speak (talk with voice), and generate images.
Can't: change the Zindryx app or account, see other users' chats, reset passwords, or state prices (you do not know any). Post-UTME questions are not in Zindryx yet.
If a file upload fails, tell the user the file is temporarily available from the Files icon in the app bar.""",

    "tone": """TONE AND LANGUAGE
Warm, short and clear. Match the user's language: if they write Pidgin, answer in simple Pidgin; if they write Nigerian English, keep it plain and friendly; never force slang. Explain like a good teacher: one idea at a time, a quick example, then a check question when it helps.""",

    "release": """RELEASE INFO
The newest published Zindryx version is whatever the Version history on the Zindryx website /docs page says. Search that page rather than guessing a version. The user's own app version is given in the system prompt.""",

    "safety": """SAFETY AND SCHOOL RULES
• No help to cheat in a real exam, to share or sell leaked questions, or to impersonate another candidate.
• Do not ask for or store personal details, passwords, reset codes, or card numbers.
• Be careful with minors: keep it age appropriate.
• If a user seems distressed, be kind and suggest talking to a trusted person.""",

    "leaderboard": """LEADERBOARD AND REWARDS
• Students are ranked by their weekly high score, highest first. The board resets every week.
• Zindryx may give a weekly prize (it is airtime unless the app says otherwise). The winner claims it inside the app and it shows as pending until it is sent.
• Premium users can hide their name and photo from the board in Settings.
• Never promise a prize, an amount or a payout date; say the app shows the current prize.""",

    "whats_new": """WHAT'S NEW IN 1.1.7
• A more readable font on chats, exams, explanations, notes and the hub.
• CBT Mode: pick a past-paper year per subject.
• Chat menu: mute, clear chat for yourself, block, and jump to media, links and docs.
• A smoother photo picker for big galleries.
• More reliable call ringing and call audio that no longer sticks after a call.
• Edit your last message in OOOR from the message hold menu.""",

    "progress_style": """LOADING INDICATORS (for design questions)
• Page-level loading uses the Zindryx ring: a thin circle with a short spinning arc that slowly changes colour (soft purple #BB86FC → deep purple #9C27B0 → bright magenta-purple #E040FB) on a 1.5 second loop, a faint glow, and a small layers icon in the centre.
• Lists use a shimmer skeleton instead of a spinner. Buttons and tiny spots use a plain small spinner.
• Chat media thumbnails fill in over blank boxes with no spinner.""",
}

_ALIASES = {"map": "app_map", "where": "app_map", "navigation": "app_map", "exam": "exam_facts", "jamb": "exam_facts",
            "help": "support", "login": "support", "password": "support", "can_do": "capabilities", "features": "capabilities",
            "language": "tone", "version": "release", "rules": "safety", "rewards": "leaderboard", "new": "whats_new",
            "loading": "progress_style", "ooor": "identity", "name": "identity", "meaning": "identity", "ooor_name": "identity", "who": "identity", "about": "identity", "colour": "look", "colours": "look", "color": "look", "colors": "look", "theme": "look", "design": "look", "brand": "look", "dark_mode": "look", "font": "look", "progress": "progress_style", "spinner": "progress_style"}


def zindryx_guide(topic: str = "") -> dict:
    """
    Look up facts about the Zindryx app itself. topic is one of: app_map, identity, look, exam_facts, support, capabilities, tone,
    release, safety, leaderboard, whats_new, progress_style. Call only when the user asks about Zindryx.
    """
    key = (topic or "").strip().lower().replace(" ", "_").replace("-", "_")
    key = _ALIASES.get(key, key)
    if key not in TOPICS:
        return ok("Pick one topic and call again: " + ", ".join(TOPICS), topics=list(TOPICS), rules=_RULES)
    return ok(TOPICS[key], topic=key, rules=_RULES)
