import uuid
import re

from graph import graph, store, USER_ID
from agent.triage_agent import ITSupportTicket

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


def cancel_ticket(config, message="Ticket cancelled — nothing was saved."):
    """Clear the paused create_ticket node so the agent can continue normally."""
    graph.update_state(config, {"answer": message}, as_node="create_ticket")
    graph.invoke(None, config)


def run():
    print("=" * 60)
    print(" IT Helpdesk Agent   (type 'exit' to quit)")
    print("=" * 60)

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        graph.invoke({"query": user_input}, config)
        snapshot = graph.get_state(config)

        # ---------- status path: ticket number missing ----------
        if snapshot.values.get("needs_ticket_number"):
            num = ask_until_valid(
                "  Ticket number (e.g. INC1001): ",
                lambda v: len(v) >= 3,
                "Please enter a valid ticket number.")
            if num is None:
                print("  Okay, cancelled.")
                continue
            graph.invoke({"query": f"what is the status of ticket {num}"}, config)
            continue

        # ---------- ticket path: graph paused before create_ticket ----------
        if snapshot.next and "create_ticket" in snapshot.next:

            # 0. If the GUARD escalated (user didn't ask for a ticket), confirm first
            if snapshot.values.get("route") == "question":
                print("\nI couldn't find an answer to that in the support manual.")
                if input("Open a support ticket for this? (y/n): ").strip().lower() != "y":
                    cancel_ticket(config, "No ticket was created.")
                    continue

            draft = ITSupportTicket(**snapshot.values["draft_ticket"])

            # 1. collect missing required fields (cancellable)
            gaps = draft.missing_fields()
            if gaps:
                print(f"\nI need a bit more before I can log this ({', '.join(gaps)}). "
                      f"Type 'cancel' to stop.")

            aborted = False
            if "name" in gaps:
                v = ask_until_valid("  Your name: ", lambda x: len(x) >= 2,
                                    "Please enter your full name.")
                if v is None:
                    aborted = True
                else:
                    draft.username = v
            if not aborted and "contact" in gaps:
                v = ask_until_valid("  Your contact (email or phone): ",
                                    lambda x: bool(EMAIL.fullmatch(x) or PHONE.fullmatch(x)),
                                    "That doesn't look like a valid email or phone.")
                if v is None:
                    aborted = True
                else:
                    draft.contact_no = v

            if aborted:
                cancel_ticket(config)
                print("[CANCELLED] Ticket was not created.")
                continue

            # 2. review loop: approve / edit / cancel
            while True:
                print("\n--- REVIEW TICKET ---")
                print(f"  1. Name    : {draft.username}")
                print(f"  2. Contact : {draft.contact_no}")
                print(f"  3. Urgency : {draft.urgency}")
                print(f"  4. Issue   : {draft.case_history}")
                choice = input("Approve (y) / Edit field (1-4) / Cancel (n): ").strip().lower()

                if choice == "y":
                    draft = ITSupportTicket(**draft.model_dump())           # final validation
                    store.put(("profile", USER_ID), "contact_info",         # remember for next time
                              {"username": draft.username, "contact_no": draft.contact_no})
                    graph.update_state(config, {"draft_ticket": draft.model_dump()})
                    graph.invoke(None, config)                              # resume -> saves ticket
                    break

                elif choice in ("n", "cancel", "exit", "quit"):
                    cancel_ticket(config)
                    print("[CANCELLED] Ticket was not created.")
                    break

                elif choice == "1":
                    v = ask_until_valid("  Name: ", lambda x: len(x) >= 2,
                                        "Please enter a full name.")
                    if v is not None:
                        draft.username = v
                elif choice == "2":
                    v = ask_until_valid("  Contact (email or phone): ",
                                        lambda x: bool(EMAIL.fullmatch(x) or PHONE.fullmatch(x)),
                                        "Not a valid email or phone.")
                    if v is not None:
                        draft.contact_no = v
                elif choice == "3":
                    v = ask_until_valid("  Urgency (Low/Medium/High): ",
                                        lambda x: x.capitalize() in ("Low", "Medium", "High"),
                                        "Choose Low, Medium or High.")
                    if v is not None:
                        draft.urgency = v.capitalize()
                elif choice == "4":
                    v = ask_until_valid("  Issue description: ", lambda x: len(x) >= 5,
                                        "Please describe the issue.")
                    if v is not None:
                        draft.case_history = v
                else:
                    print("  Please enter y, n, or 1-4.")


if __name__ == "__main__":
    run()