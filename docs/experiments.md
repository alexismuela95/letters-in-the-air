# Experiments

All the tests, with the ideas that did not work. The summary is in the [README](../README.md).

## Results with the saved recordings

One test with 20 recordings gave 15 correct answers. That is a small test, so all the recordings were tested in five groups, and the process was repeated 20 times.

![Correct answers: most similar recording 92%, network with one scale 85%, network with copies 82%, network 75%](../images/methods.png)

- **Copies help.** Each recording was also used with small changes of time and size. The network improved from 75 to 82 %.
- **The scale matters.** The model of the board adjusts each of the 120 numbers separately. That also amplifies the noise of the moments without movement. With one scale for all, the average increased to 85 %.
- **The simplest method was better here.** To compare the movement with the saved recordings, and choose the most similar one, gave 92 %. The live test changed this conclusion.

The order of the methods was the same in a harder test, with groups of consecutive recordings: 90, 83 and 79 %.

![Correct answers of the network with 4, 8, 12 and 16 recordings of each letter: 62, 72, 79 and 82%](../images/examples.png)

V and L are the most common confusion, with 39 % of the errors. In both, the movement goes down and then to the right.

## Live test

Three days later, the board asked for 40 letters, 10 of each one, and counted its own correct answers. No attempt was repeated.

![Three days later the board recognized 21 of 40 letters: the most similar recording decreased from 92 to 35%, and the network from 82 to 52.5%](../images/live.png)

- **21 of 40 correct (52.5 %).** By chance, the result would be 25 %. With only 40 letters, the 95 % interval goes from 37 to 67 %.
- **The most similar recording gave 14 of 40.** It lost its advantage. The difference with the network is not conclusive: it can be the result of chance (p = 0.17).
- **The writing changed.** The letters were shorter, and L and V had less than half of the previous rotation in one of the axes. This is the probable cause, not a demonstrated one.
- **L was the weakest letter,** with 1 of 10.

The first percentages measure how well a method recognizes the same session. They do not predict another day.

## Cleaning the recordings on the computer

The sensor is often taken and released inside the two seconds, and it is not always held with the same tilt. I wanted to know if a program could correct both problems with the recordings that already existed. The rules of the test were written before the results. The 120 letters come from the two sessions, used in both directions.

![Results in another session: without cleaning 36% and 43%, only the letter 58% and 52%, tilt corrected 30% and 36%, both 50% and 43%, cleaning network 37% and 36%](../images/cleaning.png)

- **To keep only the letter seemed to help.** The main movement is separated and stretched to 20 steps. With the most similar recording, the correct answers increased in both directions: from 14 to 22 of 40, and from 29 to 47 of 80 (43 to 69 in total, p = 0.002). The network improved in only one of them. The network was the main measure of the test and did not reach the improvement required. The third session, below, did not confirm this result.
- **The tilt can be recovered.** The board subtracts the first acceleration, so the direction of gravity is not saved. But gravity moves inside the sensor when the hand rotates, and that movement permits to calculate it. In both sessions the average was the same axis that was measured with the board flat.
- **To correct the tilt did not help.** With invented tilts and hand movement, the typical error of one letter was 12 degrees. That can add as much variation as it removes. Without hand movement the calculation is exact, so the limit is in the data.
- **A second network that cleans the movement did not help.** It learned to repair spoiled copies of one session, and that did not represent the changes of the other session.

## A third session

I recorded 80 new letters on the evening of the live test. This time the program also saved the initial acceleration, that is, how the board was really held.

| The network learned with | It recognized | Correct |
|---|---|--:|
| First day | Live test | 50 % |
| First day and third session | Live test, same evening as the third session | **68 %** |
| First day | Third session, another day | 58 % |
| First day and live test | Third session | 60.5 % |
| Live test and third session | First day, another day | 51 % |

- **The calculated tilt was confirmed.** Compared with the measured one, the typical error was 7.5 degrees, without using the measurement. In one of every ten letters it was more than 34 degrees.
- **To remove the start and the end was not confirmed.** The most similar recording of the first day recognized 44 % of the third session without cleaning and 45 % with it. In the seven combinations of sessions it improved in five, with an average of 45 to 49 %, but the network was worse in the seven.
- **Letters of the same evening help. Another day is still difficult.** The network needs examples of more days, not only more examples.

All the combinations are in [`sessions.json`](../experiments/sessions.json).

## Three versions of the network

The same 212 letters were calculated on the board with each version. Each time is the average of 20 repetitions in a row, and the table shows the median of the 212 letters.

| | Decimals | Whole numbers | **8 at a time** | 16 at a time |
|---|--:|--:|--:|--:|
| Time, normal optimization of Arduino | 149 µs | 193 µs | **43 µs** | 33 µs |
| Time, maximum optimization | 132 µs | 162 µs | **32 µs** | 30 µs |
| Memory for the numbers of the network | 16,976 bytes | 8,788 bytes | **8,788 bytes** | 5,076 bytes |
| Same letter as with decimals | reference | 212 of 212 | **212 of 212** | 212 of 212 |
| Largest difference of probability | reference | 0.6 points | **0.6 points** | 5.2 points |

- **The version of 8 at a time was selected.** The version of 16 saves more memory, but its inputs have only 8 bits. With 10,000 recordings with added noise, it changed 30 letters, and the other one 6. Its scale was also selected with the 212 letters of the table, so its result is optimistic.
- **The comparison has a limit.** The version with decimals is normal C++. It was not compared with a library that optimizes decimals.
- **Cascabel checks the calculation, not the vector instructions.** They were compared on the board and gave exactly the same numbers in the 212 letters. The automatic tests of GitHub cannot repeat this part, because it needs the processor of the board.

## Limitations

- All the recordings are from one person. Another person can obtain a different result.
- There are three sessions but only two different days.
- The live test used a network trained only with the first day. The current network learned with the three sessions and was only tested with 12 letters: 7 correct, with a 95 % interval from 32 to 81 %.
- The size of the movement changes a lot, even in the same evening. In the short test, the rotation was between 1.2 and 2.2 times the rotation of the third session, according to the letter.
- In 20 of the 80 recordings of the first day, the hand was still rotating when the two seconds ended (more than a quarter of the maximum rotation), so part of the letter was probably lost.
- The live test did not confirm the improvement of the single scale: trained with the 80 recordings, it gave 19.9 of 40 on average, and the original method 18.2.
- A high probability is not a guarantee: when the network indicated 90 % or more, it was wrong in 11 % of the cases.
- The network only knows four letters. Any other movement also receives one of them.
- The gyroscope measures rotation, not displacement. A movement without rotation of the wrist is almost invisible in the drawings.
