#!/bin/bash
tr 'A-Z' 'a-z' < /app/text.txt | grep -oE '[a-z]+' | sort | uniq -c | sort -k1,1nr -k2 | head -1 | awk '{print $2}' > /app/answer.txt
