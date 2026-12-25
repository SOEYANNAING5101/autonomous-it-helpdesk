import uuid
import re

from graph import graph, store, USER_ID
from agent.triage_agent import ITSupportTicket
import time
from monitoring import reset_turn, log_turn

EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
PHONE = re.compile(r"[\d+\-()\s]{7,}")
CANCEL_WORDS = {"cancel", "exit", "quit", "stop", "back", "no"}

def ask_until_valid(prompt, is_valid, hint):
    """Returns the value, or None if the user cancels."""
    while True:
        v = input(prompt).strip()
        if v.lower() in CANCEL_WORDS:
            return None
        if is_valid(v):
            return v
        print(f"  {hint}  (or type 'cancel' to stop)")
def review_ticket(config,snapshot):
    if snapshot.values.get("route") == "question":
        print("I couldn't find an answer to that in the support manual.")
        if input("Would you like to open a ticket for this issue? (y/n): ").strip().lower() != 'y':
            cancel_ticket(config,"No ticket was created.")
            return "escalation_declined"
    data = snapshot.values['draft_ticket']
    draft = ITSupportTicket(**data)
    gaps = draft.missing_fields()
    if gaps: 
        print(f"\n I need a bit more information before I can log this ({','.join(gaps)})."
         f" Type 'cancel' to stop.")
    if "name" in gaps:
        v = ask_until_valid("Your name: ",lambda x: len(x)>= 2, "Please enter your full name")
        if v is None:
            cancel_ticket(config)
            return 'cancelled'
        else:
            draft.username = v
    if "contact" in gaps:
        v = ask_until_valid("Your contact(email or phone): ",lambda x: bool(EMAIL.fullmatch(x) or PHONE.fullmatch(x)), "Please enter valid email or phone")
        if v is None:
            cancel_ticket(config)
            return 'cancelled'
        else:
            draft.contact_no = v
    while True:
        print("\n--- REVIEW TICKET ---")
        print(f"  1. Name    : {draft.username}")
        print(f"  2. Contact : {draft.contact_no}")
        print(f"  3. Urgency : {draft.urgency}")
        print(f"  4. Issue   : {draft.case_history}")
        choice = input("Approve (y) / Edit field (1-4) / Cancel (n): ").strip().lower()
        if choice == 'y':
            draft = ITSupportTicket(**draft.model_dump())
            store.put(('profile',USER_ID),"contact_info",
                      {"username":draft.username, "contact_no":draft.contact_no})
            graph.update_state(config,{"draft_ticket": draft.model_dump()})
            graph.invoke(None,config)
            return "ticket_created"
        elif choice=="n" or choice in CANCEL_WORDS:
            cancel_ticket(config)
            return 'cancelled'
        elif choice == '1':
            v = ask_until_valid(" Your name: ",lambda x: len(x)>= 2, "Please enter your full name")
            if v is not None:
                draft.username = v
        elif choice == '2':
            v = ask_until_valid(" Your contact(email or phone): ",lambda x: bool(EMAIL.fullmatch(x) or PHONE.fullmatch(x)), "Please enter valid email or phone")
            if v is not None:
                draft.contact_no = v
        elif choice == '3':
            v = ask_until_valid(" Urgency (Low/Medium/High): ",lambda x:x.capitalize() in ("Low","Medium","High"), "Choose Low, Medium or High.")
            if v is not None:
                draft.urgency = v.capitalize()
        elif choice == '4':
            v = ask_until_valid(" Issue description: ",lambda x: len(x) >=5, "Please describe the issue")
            if v is not None:
                draft.case_history = v
        else:
            print(" Please enter y, n, or 1-4")


def cancel_ticket(config, message="Ticket cancelled — nothing was saved."):
    """Clear the paused create_ticket node so the agent can continue normally."""
    graph.update_state(config, {"answer": message}, as_node="create_ticket")
    graph.invoke(None, config)


def run():
    print("=" * 60)
    print(" IT Helpdesk Agent   (type 'exit' to quit)")
    print("=" * 60)
    session_id = input("Session ID (press Enter for a new chat): ").strip() or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}
    print(f"Session ID: {session_id}")
    snapshot = graph.get_state(config)
    if snapshot.values:
        print(f"Welcome back. Loaded {len(snapshot.values.get('history', []))} messages.")
    else:
        print("No saved chat with this ID, Starting a new one.")
    if 'create_ticket' in snapshot.next:
        print("You have an unfinished ticket. Let's finish it first.")
        review_ticket(config,snapshot)
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        reset_turn()
        t0 = time.perf_counter()
        outcome = 'answered'
        try:
            graph.invoke({"query": user_input}, config)
            snapshot = graph.get_state(config)          
            if snapshot.values.get("needs_ticket_number"):
                num = ask_until_valid(
                    "  Ticket number (e.g. INC1001): ",
                    lambda v: len(v) >= 3,
                    "Please enter a valid ticket number.")
                if num is None:
                    print("  Okay, cancelled.")
                    outcome = 'cancelled'
                    continue
                graph.invoke({"query": f"what is the status of ticket {num}"}, config)
                outcome = 'status_lookup'
                continue
            if snapshot.next and "create_ticket" in snapshot.next:
                outcome = review_ticket(config,snapshot)
        finally:
            rec = log_turn(
                query=user_input,
                route=graph.get_state(config).values.get("route"),
                outcome=outcome,
                latency_ms=round((time.perf_counter() - t0) * 1000),
            )
            print(f"[METRICS] {rec['latency_ms']}ms · {rec['llm_calls']} LLM calls · "
                  f"{rec['prompt_tokens'] + rec['completion_tokens']} tokens · ${rec['cost_usd']:.4f}")



if __name__ == "__main__":
    run()