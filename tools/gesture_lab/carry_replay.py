# SPDX-License-Identifier: Apache-2.0

"""Demonstrate equal gaze loss during tightening with different relaxed references."""

from gesture_lab.engine import STARTER, PreviewStream  # Run the actual starter FACE preview without a receiver.
from gesture_lab.runtime.carry_eye_study import CarryEyeStudy  # Match the delivery observer's pairing rules.


def carry_demo() -> dict:
    """Replay four identical eyelid efforts with scripted hand labels and independent ray availability.

    The second effort in each condition loses seven gaze rays during tightening.
    Only the free-hand example also loses seven rays immediately beforehand.
    The labels are scripted inputs. No hand forces, robot motion or wearer intent are measured.
    """
    stream = PreviewStream(STARTER)  # Keep one recognition history across the entire demonstration.
    study = CarryEyeStudy()  # Start with no prior baseline or hand evidence.
    cases = (
        ("free", "none"),  # Intact gaze through the first relaxed and tight windows.
        ("free", "both"),  # Equal loss on either side of the onset of tightening.
        ("supported", "none"),  # Repeat the intact reference with the other hand label.
        ("supported", "tight"),  # Match the lost tight rays while keeping the relaxed reference intact.
    )
    for attempt, (support, loss) in enumerate(cases):
        for packet in range(60):  # At 25 Hz each effort spans 1.2 s relaxed, 0.8 s tight and 0.4 s released.
            sequence = 60 * attempt + packet  # Never reuse a packet identifier when the label changes.
            lid = 0.42 if 30 <= packet < 50 else 0.04  # The lid stimulus is identical across all attempts.
            # Keep both closure channels below wink onset while driving the two tighteners together.
            weights = dict(EyesClosedL=0.06, EyesClosedR=0.05, LidTightenerL=lid, LidTightenerR=lid)
            # The two losses overlap exactly during tightening. Only the earlier baseline differs.
            missing = (loss == "both" and 23 <= packet < 30) or (loss != "none" and 30 <= packet < 37)
            for poll in range(4):  # Poll at 100 Hz for one fresh read and three cached reads per packet.
                frame = {
                    "t": (4 * sequence + poll) / 100,  # Match the callback clock without accumulating drift.
                    "sequence": sequence,  # Only the first poll may count toward the sample denominator.
                    "weights": weights,  # No support label or ray flag enters the classifier.
                    "valid": True,  # A missing gaze ray leaves the separate facial stream intact.
                }
                command, diagnostic, now, _, _ = stream.step(frame)  # Preserve the measured preview decision.
                study.offer(command, diagnostic, now, sequence, not missing, preview=True)  # Offer every callback.
                study.consume(support)  # Pair that same callback with its scripted hand condition.
    study.finish()  # Close the synthetic round without implying a physical transfer.
    return study.status()  # Release only the bounded aggregate accepted by render_carry.
