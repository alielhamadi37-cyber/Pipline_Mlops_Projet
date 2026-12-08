from agents.validation_agent.validation_agent import ValidationAgent


def main():
    metrics = {
        "accuracy": 0.9561,
        "precision_malignant": 0.9512,
        "recall_malignant": 0.9286,
        "f1_malignant": 0.9398,
    }

    agent = ValidationAgent()
    result = agent.validate(metrics)
    agent.save_report()
    print("\nRésultat final :", result)


if __name__ == "__main__":
    main()
