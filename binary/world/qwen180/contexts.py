"""Fixed synthetic public starts. Each role has its own first eight tokens."""
import numpy as np

from ..qwen177 import tapes

SUPPORT = (
    "After packing the telescope into its case we checked the map",
    "Below the diagram there is a table showing the differences between",
    "Collect three examples of sentences with different kinds of punctuation",
    "During a typical summer the temperature near the coast will be",
    "Every new member of the orchestra had to attend a rehearsal",
    "Find the sum of the first hundred positive odd numbers and",
    "Gardens in the north need more protection from the cold because",
    "Here is a short piece of code to count the number",
    "Imagine a city where every street begins and ends at a",
    "Just before noon the old clock on the wall stopped working",
    "Knowing the length of the bridge allows the engineer to calculate",
    "Last year our team built a machine that could sort different",
    "Many people prefer to read a printed book when they travel",
    "No matter how carefully the boxes are arranged on the shelf",
    "On a clear evening it is possible to see the mountains",
    "Predict the direction in which the ball will move when the",
    "Quiet rooms are often useful for recording the sound of a",
    "Reading a letter from a friend reminded him of the time",
    "Some types of metal return to their original shape after being",
    "The meeting was moved to a different room because the first",
    "Under ordinary conditions an object will remain at rest until a",
    "Very few of the samples collected on the first day contained",
    "When planning the route remember that the last train leaves before",
    "You can use the following command to display all of the",
    "A number is divisible by three if the sum of its",
    "Both ends of the cable must be connected before the light",
    "Choose a suitable title for the following paragraph and explain why",
    "Does the order in which we visit these points change the",
    "Each of the four seasons brings a different set of challenges",
    "For this exercise write a short story about a person who",
    "Give two reasons why the value of the expression might be",
    "How many ways are there to arrange five books on a",
)

SCREEN = (
    "At the end of the concert the musicians returned for one",
    "Describe the main difference between the two methods in simple terms",
    "If a container holds exactly seven liters of water and we",
    "Once the rain had passed the children went outside to play",
    "Behind the curtain was a narrow door that led to the",
    "Explain how a computer can represent a picture using only numbers",
    "In a group of twenty people the average age is thirty",
    "Several days after planting the seeds we noticed the first signs",
    "Across the street a small crowd had gathered to watch the",
    "Compare the two arguments and point out an assumption that both",
    "Let the sides of a triangle have lengths given by the",
    "To keep the bread fresh for as long as possible you",
    "Near the top of the hill a wooden sign pointed toward",
    "Write a function that takes a list of words and returns",
    "Using only the information in the table estimate the total cost",
    "Before you turn on the equipment check that the power switch",
)

FRESH = (
    "Although the sky looked clear at first the pilot decided to",
    "Can you rewrite the following question so that a younger reader",
    "Divide the rectangle into three parts with the same area using",
    "Everyone sitting around the table agreed to try a different approach",
    "First measure the distance from the center of the wheel to",
    "Half of the seats on the bus were already taken when",
    "In the middle of the night a loud noise woke the",
    "List the steps required to convert this value into a percentage",
    "My favorite part of the exhibition was a collection of models",
    "Of the six possible outcomes exactly two satisfy the condition that",
    "Please explain what happens when you pass an empty list into",
    "Scientists often repeat a measurement several times in order to reduce",
    "The quickest way to get from the museum to the river",
    "Two workers can finish the same task in different amounts of",
    "What would change if we replaced the first sentence with a",
    "Years later she found a photograph of the village where her",
)


def batches(tokenizer):
    """Tokenize independently of sampling and reject cross-role overlap."""
    groups = [tapes.prompts(tokenizer, stems)[::tapes.DRAWS]
              for stems in (tapes.STEMS, SUPPORT, SCREEN, FRESH, (tapes.GENERATION,))]
    rows = np.concatenate(groups)
    if len(set(map(tuple, rows))) != len(rows):
        raise ValueError("reused context across roles")
    familiar, support, screen, fresh, _ = groups
    # The first scored quick forecast follows two tokens. Disjoint starts
    # there imply disjoint histories at every subsequent scored position.
    seen = set()
    for group in (familiar, support, screen, fresh):
        starts = set(map(tuple, group[:, :2]))
        if seen.intersection(starts):
            raise ValueError("reused context across scored prefixes")
        seen.update(starts)
    return familiar, np.concatenate((support, screen)), fresh
