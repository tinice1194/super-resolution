Pipeline:
1. Make the training input. Start from a clean 2040×1356 DIV2K photo. Blur it, shrink it 4× to 510×339, add sensor noise and sometimes JPEG compression. We know the clean original, so the network can learn to undo the damage.
2. Pad and cut. Pad the small image to 512×384, then cut it into 8 × 6 = 48 tiles of 64×64 pixels. Each tile gets an 8-pixel border of its neighbours, so the network sees 80×80.
3. Stage 1, Red NN. For each tile: remove noise and blur at the small size first, then enlarge 4× to 320×320 and add sharp detail the network has learned.
4. Trim and reassemble. Cut the 32-pixel border (8 × 4) off each enlarged tile, keeping the clean 256×256 centre, and put the 48 centres back together.
5. Stage 2, Yellow NN. Take a 64-pixel strip across every joint (82 strips) and let the second network blend it. It is only allowed to change pixels near the joint.
6. Crop back to 2040×1356. This is the final output.
