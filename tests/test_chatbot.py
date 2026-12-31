
"""Test the Kapalkundala AI chatbot."""

from src.chatbot import KapalkundalaChatbot


def main():
    print("\n========== KAPALKUNDALA AI CHATBOT ==========")

    # Initialize chatbot
    chatbot = KapalkundalaChatbot()

    # Test questions
    questions = [
        "নবকুমার কাকে বিবাহ করেছিলেন?",
        "কপালকুণ্ডলা কোথায় বসবাস করতেন?",
        "মতিবিবির প্রকৃত নাম কী?"
    ]

    for question in questions:
        print("\n--------------------------------")
        print("প্রশ্ন:", question)

        try:
            answer = chatbot.ask(question)

            print("\nAI উত্তর:")
            print(answer)

        except Exception as error:
            print("\nTest Error:", error)

    print("\n========== CHATBOT TEST COMPLETED ==========")


if __name__ == "__main__":
    main()
