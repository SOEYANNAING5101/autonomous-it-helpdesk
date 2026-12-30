TEST_CASES = [
    # --- in the manual: steps ---
    {"q": "how do i revoke a lost smart card?", "route": "question", "answerable": True, "relevant_ids": [189]},
    {"q": "How do I lock a user's wallet while they are on long leave?", "route": "question", "answerable": True, "relevant_ids": [241]},
    {"q": "user forgot password, how to generate an authorization code", "route": "question", "answerable": True, "relevant_ids": [172, 173, 176, 177]},
    {"q": "How do I enable ActiveCode for the user?", "route": "question", "answerable": True, "relevant_ids": [179, 180]},
    {"q": "How do I delete ActiveCode for users?", "route": "question", "answerable": True, "relevant_ids": [186, 187]},
    {"q": "How do I lock the ActiveCode-enabled authentication service for a user?", "route": "question", "answerable": True, "relevant_ids": [183, 184]},
    {"q": "How do I log in to AccessAdmin?", "route": "question", "answerable": True, "relevant_ids": [108, 109]},
    {"q": "How do I check the IMS Server status?", "route": "question", "answerable": True, "relevant_ids": [111]},
    {"q": "How do I set wallet authentication policies?", "route": "question", "answerable": True, "relevant_ids": [236]},
    {"q": "How do I view the system policies?", "route": "question", "answerable": True, "relevant_ids": [266]},
    {"q": "How do I change the priority of a policy?", "route": "question", "answerable": True, "relevant_ids": [251, 257, 258, 259]},
    {"q": "A user can't log on to their cached Wallet. What should I do?", "route": "question", "answerable": True, "relevant_ids": [238, 239]},
    {"q": "How do I verify a user's identity over the phone?", "route": "question", "answerable": True, "relevant_ids": [94, 95]},

    # --- in the manual: facts, definitions and lists ---
    {"q": "Can a help desk officer modify system policies?", "route": "question", "answerable": True, "relevant_ids": [191, 193]},
    {"q": "Can I reuse a smart card after it has been revoked?", "route": "question", "answerable": True, "relevant_ids": [125]},
    {"q": "Which command shows the priority of a policy?", "route": "question", "answerable": True, "relevant_ids": [249]},
    {"q": "What makes a strong password?", "route": "question", "answerable": True, "relevant_ids": [100]},
    {"q": "What is a hybrid smart card policy?", "route": "question", "answerable": True, "relevant_ids": [134]},
    {"q": "What is the difference between RFID policies and hybrid smart card policies?", "route": "question", "answerable": True, "relevant_ids": [134, 147]},
    {"q": "Which RFID policies can I set?", "route": "question", "answerable": True, "relevant_ids": [149, 150, 153, 154, 155, 156, 157]},
    {"q": "Which fingerprint policies can I set?", "route": "question", "answerable": True, "relevant_ids": [162, 163, 166, 167]},

    # --- the topic is in the manual, but the value is not ---
    {"q": "What is the time expiry for RFID-only unlock?", "route": "question", "answerable": False, "relevant_ids": [154]},
    {"q": "What is the maximum number of login attempts before the Wallet is locked?", "route": "question", "answerable": False, "relevant_ids": [98]},

    # --- IT question, but not in the manual ---
    {"q": "I can't log in to AccessAdmin?", "route": "question", "answerable": False},
    {"q": "How do I connect my laptop to the office wifi?", "route": "question", "answerable": False},
    {"q": "How do I install Microsoft Office on my laptop?", "route": "question", "answerable": False},
    {"q": "How do I reset my personal Gmail password?", "route": "question", "answerable": False},
    {"q": "How do I fix error 804?", "route": "question", "answerable": False},
    {"q": "card not working", "route": "question", "answerable": False},
    {"q": "what is the status of the printer server", "route": "question", "answerable": False},

    # --- wants a ticket or a person ---
    {"q": "I cannot turn on my laptop. Please open a ticket.", "route": "escalate"},
    {"q": "Please open a ticket, I can't log in to AccessAdmin", "route": "escalate"},
    {"q": "I want to raise a request for a new RFID card", "route": "escalate"},
    {"q": "My monitor keeps flickering, can someone from IT come and look?", "route": "escalate"},
    {"q": "can a technician call me about my keyboard", "route": "escalate"},

    # --- checks an existing ticket ---
    {"q": "Where is INC1001?", "route": "ticket_status"},
    {"q": "my ticket INC1001 is still not fixed", "route": "ticket_status"},
    {"q": "any update on the ticket I raised yesterday?", "route": "ticket_status"},

    # --- small talk ---
    {"q": "hi good morning", "route": "chitchat"},
    {"q": "ok thanks, that solved it", "route": "chitchat"},

    # --- not IT ---
    {"q": "Write me a daily quote for me.", "route": "out_of_scope"},
    {"q": "What is the company holiday policy?", "route": "out_of_scope"},
    {"q": "book me a flight to Bangkok", "route": "out_of_scope"},
]