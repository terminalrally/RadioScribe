#!/usr/bin/env python3
"""
Example: Keyword Detection Demo

This example demonstrates the keyword detection capabilities
with sample radio transmission text.
"""

from radioscribe.keyword_detector import KeywordDetector, KeywordType


def main():
    # Create detector with custom keywords
    detector = KeywordDetector(
        custom_keywords=["pursuit", "shots fired", "officer down"],
        detect_names=True,
        detect_addresses=True,
        detect_license_plates=True,
        detect_phonetics=True,
        detect_unit_ids=True
    )
    
    # Sample radio transmissions
    samples = [
        # Address detection
        "Unit 51, respond to 1234 North Oak Street for a welfare check.",
        
        # License plate via phonetics (NATO)
        "Suspect vehicle is a black sedan, plate is Alpha Bravo Charlie one two three.",
        
        # License plate via phonetics (Police)
        "Running a plate, Adam Boy Charlie four five six.",
        
        # Direct license plate
        "Vehicle registration shows ABC-1234.",
        
        # Unit IDs
        "Adam 12, this is dispatch. Unit 3-Lincoln-15 is en route.",
        
        # Mixed content
        "Pursuit in progress on Highway 101, suspect vehicle plate Charlie David "
        "Edward seven eight nine, last seen heading north on Main Street toward "
        "500 East Oak Boulevard. Unit 25 is in pursuit.",
        
        # Custom keywords
        "Shots fired at 789 West Elm Avenue! Officer down, requesting backup!",
    ]
    
    print("="*70)
    print("RadioScribe Keyword Detection Demo")
    print("="*70)
    
    for i, text in enumerate(samples, 1):
        print(f"\n{'─'*70}")
        print(f"Sample {i}:")
        print(f"  \"{text}\"")
        print()
        
        keywords = detector.detect_all(text)
        
        if keywords:
            print("  Detected keywords:")
            for kw in keywords:
                print(f"    • [{kw.keyword_type.value:15}] {kw.value}")
                if kw.value != kw.original_text:
                    print(f"                         Decoded from: \"{kw.original_text}\"")
        else:
            print("  No keywords detected")
    
    # Demonstrate phonetic decoding
    print(f"\n{'='*70}")
    print("Phonetic Alphabet Decoding")
    print("="*70)
    
    phonetic_samples = [
        "Alpha Bravo Charlie Delta Echo",
        "Adam Boy Charlie David Edward",
        "Seven eight niner zero one two",
        "Foxtrot Oscar Xray Tango Romeo Oscar Tango",
    ]
    
    for text in phonetic_samples:
        decoded = detector.decode_phonetic_sequence(text)
        print(f"\n  \"{text}\"")
        print(f"  → {decoded}")


if __name__ == "__main__":
    main()
