"""Primers: text the model reads before it sees your data.

A context-mixing model starts out knowing nothing; it learns the statistics
of a file while compressing it.  For a large file that is fine, but a small
file is over before the model has learned much.  So for small inputs both
the compressor and the decompressor first let the model "read" a fixed piece
of text - the *primer* - without coding anything.  When the real data starts
the model already knows common words, how HTML, JSON and source code look,
and how much to trust each of its sub-models.  It is the same idea as the
built-in dictionary of Brotli, expressed as prior experience instead of a
word list.

The primer is part of the file format: a frame that says "primer 1" can only
be decoded with exactly these bytes, so the text below must never change
(a test pins its checksum).  A different primer would get a new number.

Everything below was written for this project.  It is sample material for
the model - none of it describes or documents PuffinZip itself.
"""
from __future__ import annotations

import zlib
from typing import Dict

import numpy as np

_LANGUAGES = r'''
Hola, ¿cómo estás? Muchas gracias por tu mensaje. Hoy es un buen día para empezar algo nuevo. La casa de mi familia está cerca del centro de la ciudad, y por la mañana siempre hay mucha gente en la calle. No sé si podemos llegar a tiempo, pero lo vamos a intentar. El gobierno anunció que el próximo año habrá más trabajo para los jóvenes. Para más información, por favor escriba a nuestra oficina o visite la página principal. También es importante decir que todos los niños tienen derecho a la educación. ¿Qué hora es? Son las ocho y media de la noche.

Bonjour, comment allez-vous ? Je vous remercie de votre réponse. Il est très important de bien comprendre ce que nous faisons ici. La plupart des gens pensent que c'est une bonne idée, mais il y a aussi des problèmes. Nous avons été très heureux de vous voir hier soir à la maison. Dans cette ville, les enfants vont à l'école à pied ou en vélo. Le président a déclaré qu'il fallait trouver une solution avant la fin de l'année. Pour plus d'informations, veuillez consulter notre site ou nous écrire. Où est la gare, s'il vous plaît ? C'était une journée magnifique, avec beaucoup de soleil.

Guten Tag, wie geht es Ihnen? Vielen Dank für Ihre Nachricht. Ich möchte Ihnen heute etwas über unsere Arbeit erzählen. Die meisten Menschen in dieser Stadt fahren mit dem Zug oder mit dem Fahrrad zur Arbeit. Es ist nicht immer einfach, aber wir haben eine gute Lösung gefunden. Wenn Sie weitere Fragen haben, können Sie uns jederzeit schreiben oder anrufen. Das Wetter war gestern sehr schön, deshalb sind wir lange im Garten geblieben. Die Regierung hat beschlossen, dass die neuen Regeln ab dem nächsten Jahr gelten. Können Sie mir bitte sagen, wo der Bahnhof ist? Für die Größe der Wohnung ist der Preis natürlich viel zu hoch.

Olá, tudo bem? Muito obrigado pela sua resposta. Não sei se você já viu, mas a nova versão está disponível desde ontem. Para mais informações, visite a nossa página. Ciao, come stai? Grazie mille per il tuo messaggio. Oggi è una bella giornata e più tardi andiamo in città con gli amici. Hallo, hoe gaat het met je? Dank je wel voor je bericht, we zien elkaar morgen.

Привет, как дела? Спасибо большое за ваше письмо. Сегодня очень хорошая погода, и мы решили пойти в парк. В этом году в нашем городе открыли новую школу и большую библиотеку. Если у вас есть вопросы, пожалуйста, напишите нам, и мы обязательно ответим. Я не знаю, когда он придёт, но думаю, что это будет завтра утром. Это очень важно для всех, кто работает в этой области.

你好，最近怎么样？谢谢你的来信。今天的天气很好，我们打算下午去公园走走。如果您有任何问题，请随时与我们联系。这个项目已经进行了三年，我们希望明年可以完成。大家都知道，学习一门新的语言需要很多时间。

こんにちは、お元気ですか。お返事ありがとうございます。今日はとても良い天気なので、午後は公園に行くつもりです。ご質問がありましたら、いつでもご連絡ください。この仕事は来年の春までに終わる予定です。よろしくお願いします。
'''

_DATA = r'''
<?xml version="1.0" encoding="UTF-8"?>
<catalog xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" version="1.0">
  <item id="1001" type="book" available="true">
    <title>An Introduction to Gardening</title>
    <author>Maria Jensen</author>
    <price currency="USD">24.95</price>
    <description>A practical guide for the first year.</description>
  </item>
  <item id="1002" type="music" available="false">
    <title>Evening Songs</title>
    <author>Daniel Okafor</author>
    <price currency="EUR">12.50</price>
    <description/>
  </item>
</catalog>

<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="A short description of the page">
  <title>Welcome to the Example Page</title>
  <link rel="stylesheet" href="/static/css/style.css">
  <link rel="icon" type="image/png" href="/favicon.png">
  <style>
    body { margin: 0; padding: 0; font-family: Arial, Helvetica, sans-serif; font-size: 16px; color: #333333; background-color: #ffffff; }
    .container { width: 100%; max-width: 960px; margin: 0 auto; padding: 20px; }
    .header h1 { font-size: 2em; font-weight: bold; line-height: 1.2; text-align: center; }
    a:hover { color: #0066cc; text-decoration: underline; }
    @media (max-width: 600px) { .sidebar { display: none; } }
  </style>
  <script src="https://www.example.com/js/jquery.min.js"></script>
</head>
<body>
  <div id="header" class="header">
    <h1>Welcome</h1>
    <ul class="nav">
      <li><a href="/">Home</a></li>
      <li><a href="/about.html">About us</a></li>
      <li><a href="/products/index.html">Products</a></li>
      <li><a href="/contact.html" class="active">Contact</a></li>
    </ul>
  </div>
  <div class="container">
    <h2>Latest news</h2>
    <p>This is the <strong>first</strong> paragraph of the page. It contains a <a href="https://www.example.org/page?id=42&amp;lang=en" target="_blank">link</a> and an image.</p>
    <p><img src="/images/photo.jpg" alt="A photo" width="640" height="480"></p>
    <table border="0" cellpadding="4" cellspacing="0">
      <tr><th>Name</th><th>Date</th><th>Price</th></tr>
      <tr><td>First item</td><td>2021-03-15</td><td align="right">$19.99</td></tr>
      <tr><td>Second item</td><td>2022-11-02</td><td align="right">$5.00</td></tr>
    </table>
    <form action="/search" method="post">
      <label for="q">Search:</label>
      <input type="text" id="q" name="q" value="" placeholder="Type here">
      <input type="hidden" name="page" value="1">
      <select name="order"><option value="date" selected>Date</option><option value="name">Name</option></select>
      <button type="submit" class="btn btn-primary">Submit</button>
    </form>
  </div>
  <div id="footer"><p>&copy; 2023 Example Company. All rights reserved. &nbsp;|&nbsp; <a href="mailto:info@example.com">info@example.com</a></p></div>
  <script type="text/javascript">
    document.addEventListener("DOMContentLoaded", function () {
      var items = document.querySelectorAll(".nav li a");
      for (var i = 0; i < items.length; i++) {
        items[i].addEventListener("click", function (event) { console.log("clicked: " + event.target.href); });
      }
    });
  </script>
</body>
</html>

{
  "id": 12345,
  "name": "Example Project",
  "description": "A short description of the project.",
  "version": "1.2.3",
  "type": "module",
  "private": true,
  "enabled": false,
  "license": null,
  "created_at": "2023-06-01T12:30:45Z",
  "updated_at": "2024-01-15T08:05:00.000Z",
  "url": "https://api.example.com/v1/projects/12345",
  "owner": {"id": 77, "username": "jsmith", "email": "john.smith@example.com", "first_name": "John", "last_name": "Smith"},
  "tags": ["web", "data", "tools"],
  "scripts": {"start": "node index.js", "build": "npm run build", "test": "jest --coverage"},
  "dependencies": {"express": "^4.18.2", "lodash": "^4.17.21", "react": "^18.2.0"},
  "items": [
    {"id": 1, "title": "First item", "status": "active", "count": 10, "price": 19.99, "value": 0.5},
    {"id": 2, "title": "Second item", "status": "pending", "count": 0, "price": 5.0, "value": -1.25},
    {"id": 3, "title": "Third item", "status": "closed", "count": 250, "price": 100, "value": null}
  ],
  "result": {"success": true, "code": 200, "message": "OK", "errors": [], "data": {"total": 3, "page": 1, "per_page": 20}}
}

id,name,email,country,city,date,amount,status
1,John Smith,john.smith@example.com,United States,New York,2023-01-15,120.50,paid
2,Maria Garcia,maria.garcia@example.com,Spain,Madrid,2023-01-16,89.00,paid
3,Wei Chen,wei.chen@example.com,China,Shanghai,2023-01-18,1500.00,pending
4,Anna Müller,anna.mueller@example.de,Germany,Berlin,2023-02-01,42.75,refunded
5,Ahmed Hassan,ahmed.hassan@example.com,Egypt,Cairo,2023-02-03,0.00,cancelled

2023-08-14 09:15:02,118 INFO  [main] Starting application version 2.4.1
2023-08-14 09:15:02,541 INFO  [main] Loading configuration from /etc/app/config.yaml
2023-08-14 09:15:03,007 DEBUG [worker-1] Connecting to database at localhost:5432
2023-08-14 09:15:03,250 WARN  [worker-1] Connection attempt 1 failed, retrying in 5 seconds
2023-08-14 09:15:08,264 INFO  [worker-1] Connection established
2023-08-14 09:16:41,930 ERROR [worker-3] Failed to process request: java.lang.NullPointerException
	at com.example.service.UserService.findById(UserService.java:142)
	at com.example.controller.UserController.getUser(UserController.java:58)
192.168.1.25 - - [14/Aug/2023:09:17:12 +0000] "GET /index.html HTTP/1.1" 200 5123 "-" "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
192.168.1.25 - - [14/Aug/2023:09:17:13 +0000] "GET /static/css/style.css HTTP/1.1" 304 0 "http://www.example.com/index.html" "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/116.0"
10.0.0.7 - admin [14/Aug/2023:09:18:40 +0000] "POST /api/v1/login HTTP/1.1" 401 87 "-" "curl/7.88.1"
Aug 14 09:20:01 server01 sshd[2201]: Accepted publickey for deploy from 203.0.113.45 port 51234 ssh2
Aug 14 09:20:05 server01 kernel: [12345.678901] eth0: link up, 1000 Mbps, full duplex
Traceback (most recent call last):
  File "/usr/lib/python3.11/site-packages/app/main.py", line 87, in <module>
    main()
  File "/usr/lib/python3.11/site-packages/app/main.py", line 52, in main
    result = process(data)
ValueError: invalid literal for int() with base 10: 'abc'

# Configuration file
[general]
name = example
debug = false
log_level = info
max_connections = 100
timeout = 30

[database]
host = localhost
port = 5432
user = admin
password = secret
database = production

server:
  host: 0.0.0.0
  port: 8080
  workers: 4
logging:
  level: INFO
  file: /var/log/app/server.log
services:
  web:
    image: nginx:latest
    ports:
      - "80:80"
      - "443:443"
    environment:
      - NODE_ENV=production
    volumes:
      - ./data:/var/lib/data
    depends_on:
      - db
    restart: always

# Project Title

A short description of what this project does and who it is for.

## Installation

```bash
git clone https://github.com/example/project.git
cd project
pip install -r requirements.txt
npm install
```

## Usage

1. Open the settings file and change the options you need.
2. Run the program with `python main.py --input data.csv --output result.json`.
3. Check the output folder for the results.

| Option | Default | Description |
|--------|---------|-------------|
| `--verbose` | `false` | Print more information |
| `--threads` | `4` | Number of worker threads |

**Note:** this feature is *experimental*. See the [documentation](https://example.com/docs) for details.

- [x] Add tests
- [ ] Update the documentation

From: Sarah Miller <sarah.miller@example.com>
To: David Brown <david.brown@example.org>
Subject: Re: Meeting on Thursday
Date: Mon, 14 Aug 2023 10:32:05 +0200
Content-Type: text/plain; charset="utf-8"
MIME-Version: 1.0

GET /api/v1/users?page=2&limit=50 HTTP/1.1
Host: api.example.com
User-Agent: Mozilla/5.0
Accept: application/json, text/plain, */*
Accept-Encoding: gzip, deflate, br
Accept-Language: en-US,en;q=0.9
Authorization: Bearer abcdef0123456789
Connection: keep-alive

HTTP/1.1 200 OK
Content-Type: application/json; charset=utf-8
Content-Length: 1024
Cache-Control: no-cache, no-store, must-revalidate
Set-Cookie: session=xyz789; Path=/; HttpOnly; Secure
'''

_CODE = r'''
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example module: read a file, count the words and print the result."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)
DEFAULT_TIMEOUT = 30


class Config:
    """Holds the settings of the application."""

    def __init__(self, name: str, path: Optional[str] = None, verbose: bool = False) -> None:
        self.name = name
        self.path = path
        self.verbose = verbose
        self._cache: Dict[str, Any] = {}

    def __repr__(self) -> str:
        return f"Config(name={self.name!r}, path={self.path!r})"

    @property
    def is_valid(self) -> bool:
        return self.path is not None and os.path.exists(self.path)

    def load(self):
        if not self.is_valid:
            raise ValueError("invalid path: %s" % self.path)
        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for key, value in data.items():
            self._cache[key] = value
        return self._cache


def count_words(lines: List[str]) -> Dict[str, int]:
    counts = defaultdict(int)
    for line in lines:
        for word in line.strip().lower().split():
            counts[word] += 1
    return dict(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Count the words in a file.")
    parser.add_argument("input", help="path of the input file")
    parser.add_argument("-o", "--output", default=None, help="where to write the result")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    try:
        with open(args.input) as fh:
            lines = fh.readlines()
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    result = count_words(lines)
    for i, (word, n) in enumerate(sorted(result.items(), key=lambda x: -x[1])):
        if i >= 10:
            break
        print("%-20s %d" % (word, n))
    x = np.zeros((3, 4), dtype=np.float32)
    if len(result) == 0 or x is None:
        return 0
    elif args.verbose:
        logger.info("done: %d words", len(result))
    else:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

/*
 * Example program: read numbers from a file and print their sum.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define BUFFER_SIZE 1024
#define MAX(a, b) ((a) > (b) ? (a) : (b))

typedef struct node {
    int value;
    char *name;
    struct node *next;
} node_t;

static int count = 0;

static node_t *node_new(int value, const char *name)
{
    node_t *n = (node_t *)malloc(sizeof(node_t));
    if (n == NULL) {
        fprintf(stderr, "error: out of memory\n");
        return NULL;
    }
    n->value = value;
    n->name = strdup(name);
    n->next = NULL;
    count++;
    return n;
}

int main(int argc, char *argv[])
{
    char buffer[BUFFER_SIZE];
    unsigned long total = 0;
    size_t len;
    int i;
    FILE *fp;

    if (argc < 2) {
        printf("usage: %s <file>\n", argv[0]);
        return 1;
    }
    fp = fopen(argv[1], "rb");
    if (!fp) {
        perror("fopen");
        exit(EXIT_FAILURE);
    }
    while (fgets(buffer, sizeof(buffer), fp) != NULL) {
        len = strlen(buffer);
        if (len > 0 && buffer[len - 1] == '\n')
            buffer[len - 1] = '\0';
        total += (unsigned long)atoi(buffer);
    }
    fclose(fp);
    for (i = 0; i < argc; i++) {
        switch (argv[i][0]) {
        case '-':
            break;
        default:
            continue;
        }
    }
    printf("total = %lu, count = %d\n", total, count);
    return 0;
}

#include <iostream>
#include <vector>
#include <string>
#include <map>

namespace example {

template <typename T>
class Stack {
public:
    Stack() : size_(0) {}
    virtual ~Stack() = default;
    void push(const T& item) { items_.push_back(item); ++size_; }
    bool empty() const { return items_.empty(); }
private:
    std::vector<T> items_;
    std::size_t size_;
};

}  // namespace example

int main() {
    std::map<std::string, int> counts;
    std::vector<int> values = {1, 2, 3};
    for (const auto& v : values) {
        std::cout << "value: " << v << std::endl;
    }
    return 0;
}

package com.example.service;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * A simple service that stores users in memory.
 *
 * @author Example
 */
public class UserService {
    private static final int MAX_USERS = 1000;
    private final Map<Integer, String> users = new HashMap<>();

    public UserService() {
    }

    public String findById(int id) throws IllegalArgumentException {
        if (!users.containsKey(id)) {
            throw new IllegalArgumentException("User not found: " + id);
        }
        return users.get(id);
    }

    @Override
    public String toString() {
        return "UserService{" + "users=" + users.size() + '}';
    }

    public static void main(String[] args) {
        List<String> names = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            names.add(args[i]);
        }
        System.out.println("Hello, World! " + names);
    }
}

'use strict';

const fs = require('fs');
const path = require('path');
import React, { useState, useEffect } from 'react';
import { fetchItems } from './api';

export default function ItemList({ title, onSelect }) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchItems()
      .then((response) => response.json())
      .then((data) => {
        setItems(data.items || []);
        setLoading(false);
      })
      .catch((error) => console.error('Error:', error));
  }, []);

  if (loading) {
    return <div className="loading">Loading...</div>;
  }
  return (
    <ul className="item-list">
      {items.map((item) => (
        <li key={item.id} onClick={() => onSelect(item)}>{item.name}</li>
      ))}
    </ul>
  );
}

async function loadConfig(fileName) {
  try {
    const text = await fs.promises.readFile(path.join(__dirname, fileName), 'utf8');
    const config = JSON.parse(text);
    if (typeof config.port !== 'number' || config.port === undefined) {
      throw new Error(`Invalid port: ${config.port}`);
    }
    return { ...config, loaded: true };
  } catch (err) {
    console.log(err.message);
    return null;
  }
}

module.exports = { loadConfig };

interface User {
  id: number;
  name: string;
  email?: string;
  roles: string[];
}

export class UserStore {
  private users: Map<number, User> = new Map();
  constructor(private readonly baseUrl: string) {}
  public async get(id: number): Promise<User | undefined> {
    return this.users.get(id);
  }
}

package main

import (
	"errors"
	"fmt"
	"net/http"
	"os"
)

type Server struct {
	Addr    string
	Handler http.Handler
}

func (s *Server) Start() error {
	if s.Addr == "" {
		return errors.New("address is empty")
	}
	fmt.Printf("listening on %s\n", s.Addr)
	return http.ListenAndServe(s.Addr, s.Handler)
}

func main() {
	srv := &Server{Addr: ":8080"}
	if err := srv.Start(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};

#[derive(Debug, Clone)]
pub struct Counter {
    counts: HashMap<String, usize>,
}

impl Counter {
    pub fn new() -> Self {
        Counter { counts: HashMap::new() }
    }

    pub fn add(&mut self, word: &str) {
        *self.counts.entry(word.to_string()).or_insert(0) += 1;
    }
}

fn main() -> io::Result<()> {
    let mut file = File::open("input.txt")?;
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    let mut counter = Counter::new();
    for word in text.split_whitespace() {
        counter.add(word);
    }
    println!("{:?}", counter);
    Ok(())
}

using System;
using System.Collections.Generic;
using System.Linq;

namespace Example.App
{
    public class Program
    {
        public static void Main(string[] args)
        {
            var numbers = new List<int> { 1, 2, 3 };
            foreach (var n in numbers.Where(x => x > 1))
            {
                Console.WriteLine($"Number: {n}");
            }
        }
    }
}

<?php
function get_user($id) {
    global $db;
    $stmt = $db->prepare("SELECT * FROM users WHERE id = ?");
    $stmt->execute(array($id));
    $row = $stmt->fetch();
    if (!$row) {
        return null;
    }
    return array('id' => $row['id'], 'name' => $row['name']);
}
echo "Hello, " . htmlspecialchars($_GET['name']) . "!\n";
?>

CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTO_INCREMENT,
    username VARCHAR(50) NOT NULL UNIQUE,
    email VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE INDEX idx_users_email ON users (email);
INSERT INTO users (username, email) VALUES ('jsmith', 'john.smith@example.com');
INSERT INTO users (username, email) VALUES ('mgarcia', 'maria.garcia@example.com');
SELECT u.id, u.username, COUNT(o.id) AS order_count, SUM(o.amount) AS total
FROM users u
LEFT JOIN orders o ON o.user_id = u.id
WHERE u.is_active = 1 AND o.created_at >= '2023-01-01'
GROUP BY u.id, u.username
HAVING COUNT(o.id) > 0
ORDER BY total DESC
LIMIT 10;
UPDATE users SET email = 'new@example.com' WHERE id = 42;
DELETE FROM orders WHERE status = 'cancelled';

#!/bin/bash
set -e

DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT=${1:-output}

if [ ! -d "$OUTPUT" ]; then
    mkdir -p "$OUTPUT"
fi
for file in "$DIR"/*.txt; do
    echo "Processing $file ..."
    grep -v '^#' "$file" | sort | uniq -c > "$OUTPUT/$(basename "$file").count" || exit 1
done
export PATH="$HOME/bin:/usr/local/bin:$PATH"
echo "Done."

CC = gcc
CFLAGS = -Wall -O2 -g
OBJS = main.o util.o

all: program

program: $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f *.o program

.PHONY: all clean

FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["python", "main.py"]

diff --git a/src/main.c b/src/main.c
index 3f2a1bc..9d4e7a0 100644
--- a/src/main.c
+++ b/src/main.c
@@ -10,7 +10,7 @@ int main(int argc, char *argv[])
 {
-    int count = 0;
+    int count = 1;
     return count;
 }
'''

_ENGLISH = r'''
The first thing you notice when you arrive in the town is how quiet it is. There are only a few cars on the main street, and most of the people you see are walking or riding bicycles. The shops open at nine in the morning and close at six in the evening, except on Sundays, when almost everything is closed. If you want to buy something to eat, there is a small market near the station where farmers sell fresh bread, cheese, fruit and vegetables. It is not a place where much happens, but that is exactly why so many visitors come back year after year.

She had been waiting for almost an hour when the door finally opened. "I'm sorry I'm late," he said, taking off his coat. "The train was delayed again, and then I couldn't find a taxi." She looked at him for a moment and smiled. "It doesn't matter. You're here now. Would you like something to drink?" He nodded and sat down at the table by the window. Outside it had started to rain, and the lights of the city were reflected in the wet street. Neither of them said anything for a while. Then she asked, "So, what did they say? Did you get the job?" He shook his head slowly. "I don't know yet. They told me they would call next week."

Dear Mr. Thompson,

Thank you for your letter of 12 March regarding your recent order. We are very sorry to hear that the product arrived damaged, and we would like to apologize for the inconvenience this has caused. We have arranged for a replacement to be sent to you as soon as possible, and you should receive it within five working days. You do not need to return the original item. If you have any further questions, please do not hesitate to contact our customer service team by phone on 555-0142 or by email at support@example.com, quoting your order number. We appreciate your business and look forward to serving you again in the future.

Yours sincerely,
Jennifer Clark
Customer Service Manager

Hi everyone,

Just a quick reminder that our next meeting will take place on Thursday at 2:30 pm in the main conference room. Please let me know by tomorrow if you are not able to attend. I have attached the agenda and the minutes from last month. The main topics will be the budget for next year, the schedule for the new project, and any other business. Could each team leader please prepare a short update of about five minutes? Thanks a lot, and see you all then.

Best regards,
Michael

Researchers at the university have developed a new method for measuring the amount of water stored in soil. According to the study, which was published on Monday, the technique is both cheaper and more accurate than existing approaches. The results suggest that the effect of temperature on plant growth may be larger than previously thought. "We were surprised by how strong the relationship was," said the lead author of the paper. The team collected data from more than two hundred sites over a period of ten years. Although the findings are based on a relatively small number of samples, the researchers believe that they could have important implications for agriculture, particularly in regions where rainfall is becoming less reliable. Further work is needed to determine whether the same pattern can be observed in other parts of the world.

In this paper we present a simple algorithm for the problem described above and analyze its performance. The main contribution of this work is to show that the proposed approach achieves better results than previous methods while using significantly less memory. The rest of the paper is organized as follows. Section 2 gives an overview of related work. Section 3 describes the model and introduces the notation used throughout. In Section 4 we present the experimental results, and Section 5 concludes with a discussion of possible directions for future research. Let x be a vector of n real numbers, and let f(x) denote the value of the function at x. For example, if the input size is doubled, the running time increases by a factor of four in the worst case. Table 1 shows the average error for each of the three data sets; as can be seen in Figure 2, the difference between the two systems is small but statistically significant.

To install the software, follow these steps. First, download the latest version from the website and save the file to your computer. Next, double-click the file to start the installation and follow the instructions on the screen. When the installation is complete, restart your computer. To change the settings, open the main menu, select "Options", and then click the "Advanced" tab. Make sure that the box next to "Check for updates automatically" is selected. If the program does not start, or if you see an error message, check that your system meets the minimum requirements listed below. Note that you must be logged in as an administrator to perform this operation. Warning: do not turn off the device while the update is in progress, because this may cause permanent damage. For more information, see the user guide or visit our support page.

The government announced on Tuesday that it would increase spending on public transport by more than 2 billion dollars over the next five years. The prime minister said the plan would create thousands of new jobs and help reduce traffic in the country's largest cities. Opposition leaders criticized the proposal, arguing that it does not go far enough and that taxes would have to rise to pay for it. Meanwhile, the central bank left interest rates unchanged at 4.5 percent, as most economists had expected. Shares in European markets closed slightly higher, while the price of oil fell to its lowest level since last October. A spokesperson for the company declined to comment on reports that it is planning to cut up to 1,200 jobs. Police said that three people were injured in the accident, which happened at around 7:45 a.m. local time, and that an investigation is under way.

Preheat the oven to 180 degrees. In a large bowl, mix together the flour, sugar, baking powder and a pinch of salt. In another bowl, beat the eggs with the milk and the melted butter, then pour the mixture into the dry ingredients and stir until just combined. Do not mix too much. Pour the batter into a greased tin and bake for 35 to 40 minutes, or until a knife inserted in the middle comes out clean. Leave to cool for ten minutes before removing from the tin. Serve warm with fresh fruit or a little cream. This recipe makes enough for six people and can be kept in the fridge for up to three days.

I bought this about two months ago and I have been using it almost every day since then. Overall I am really happy with it. The quality is much better than I expected for the price, and it was very easy to set up. The battery lasts all day, the screen is bright and clear, and the sound is surprisingly good. The only thing I don't like is that the cable is a bit too short. Delivery was fast and the package arrived in perfect condition. I would definitely recommend it to anyone who is looking for something simple that just works. Five stars!

People often ask why it is so difficult to change a habit. Part of the answer is that most of what we do each day is not the result of a decision at all. We get up, make coffee, check our messages and travel to work without really thinking about any of it. This is useful, because it leaves the mind free for other things, but it also means that a habit, once formed, is hard to break. Those who succeed usually do not rely on willpower alone. Instead, they change something small in their surroundings, so that the old behavior becomes a little harder and the new one a little easier. They also know that it takes time, and that there will be days when things go wrong. What matters in the long run is not being perfect but simply beginning again.

When I was a child, my grandmother used to tell us stories about the village where she grew up. There was no electricity in those days, and the nearest school was more than an hour away on foot. Every morning she and her brothers would leave the house before the sun came up, carrying their books and a piece of bread for lunch. In winter the snow was sometimes so deep that they could not go at all. She always said that those were the happiest years of her life, although they had very little money and had to work hard. I did not understand what she meant until many years later, when I had children of my own.

The history of the region goes back more than two thousand years. The first known settlement was built on the hill above the river, where the old castle now stands. During the Middle Ages the town became an important center of trade, and many of the buildings from that period can still be seen today. In the nineteenth century the arrival of the railway brought new industries and a rapid growth in population. Much of the town was destroyed during the war, but it was carefully rebuilt in the years that followed. Today it is home to about 85,000 people and is known for its university, its museums and its annual music festival, which takes place in the last week of July.

Regular exercise is one of the most important things you can do for your health. It can help you control your weight, lower your blood pressure, and reduce the risk of heart disease and some other conditions. Adults should try to be active for at least thirty minutes a day, five days a week. You do not have to join a gym; walking, swimming, cycling and even working in the garden all count. If you have not exercised for a long time, start slowly and gradually increase the amount you do. Talk to your doctor before beginning a new program if you have any medical problems or if you are taking medication. Remember to drink plenty of water, and stop immediately if you feel pain or have difficulty breathing.

This agreement is made between the company and the customer and sets out the terms and conditions under which the service is provided. By using the service, you agree to be bound by these terms. The company reserves the right to change the terms at any time without prior notice. The customer shall be responsible for any costs arising from the use of the account, including but not limited to charges incurred by third parties. Neither party shall be liable for any failure to perform its obligations where such failure is due to circumstances beyond its reasonable control. This agreement shall be governed by the laws of the state in which the company has its registered office. If any provision of this agreement is found to be invalid, the remaining provisions shall continue in full force and effect.

What is the best way to learn a new language? There is no single answer that is right for everyone, but most teachers agree on a few points. First, a little practice every day is better than a lot of practice once a week. Second, you should not be afraid of making mistakes; they are a natural part of learning. Third, try to use the language for something you actually care about, whether that is reading the news, watching films, or talking to friends. Many students spend years studying grammar and still cannot hold a simple conversation, because they have never had to. On the other hand, people who move to another country often learn very quickly, simply because they need to understand and to be understood.

Q: How do I reset my password?
A: Click "Forgot password" on the login page and enter your email address. We will send you a link that you can use to choose a new password. The link is valid for 24 hours.

Q: Can I use my account on more than one device?
A: Yes. You can sign in on up to five devices at the same time.

Q: Why was my payment declined?
A: This can happen for several reasons. Please check that the card number, the expiry date and the security code are correct, and that there is enough money in your account. If the problem continues, contact your bank.

Monday, January 6 - Cloudy in the morning with some light rain in the north; sunny periods in the afternoon. High 8, low 2. Tuesday will be colder, with a chance of snow on higher ground and strong winds from the west. The rest of the week looks mostly dry, but temperatures are expected to stay below average for the time of year.

The home team won the match 3-1 on Saturday in front of a crowd of more than 40,000. The first goal came after only twelve minutes, and the second followed just before half time. The visitors played better in the second half and scored once, but it was too late to change the result. "I am proud of the players," the coach said afterwards. "We have worked very hard this season, and today everybody could see the difference." The team is now in second place, two points behind the leaders, with four games left to play.

It was the kind of problem that seems impossible until somebody solves it, and then seems obvious. For a long time nobody had been able to explain why the numbers did not add up. The measurements had been repeated again and again, by different people using different instruments, and the answer was always the same. Some thought there must be an error in the theory; others believed that something was missing from the experiment. In the end both groups turned out to be partly right. The explanation, when it finally came, was so simple that many of those who had worked on the question for years could hardly believe it. But that is often how science moves forward: not in a straight line, and not all at once, but one small step after another.

Before you begin, make sure you have everything you need. You will also want to give yourself enough time, because there is nothing worse than having to hurry. Think about what could go wrong and how you would deal with it. Then take a deep breath and start. Most of the things we worry about never happen, and the ones that do are usually not as bad as we imagined. Whatever the result, you will know more than you did before, and the next time will be easier. And if it works, which it very often does, you will wonder why you waited so long.
'''


def _build() -> bytes:
    text = _LANGUAGES + _DATA + _CODE + _ENGLISH
    return text.encode("utf-8")


#: primer id -> its bytes.  Id 0 means "no primer".
PRIMERS: Dict[int, bytes] = {1: _build()}

#: CRC-32 of each primer; checked on import so an accidental edit cannot silently break decoding.
_CHECKSUMS: Dict[int, int] = {1: 0x773D97C3}

_ARRAYS: Dict[int, np.ndarray] = {}


def get(primer_id: int) -> np.ndarray:
    """The primer as a uint8 array (empty for id 0).  Do not modify it."""
    arr = _ARRAYS.get(primer_id)
    if arr is None:
        data = PRIMERS[primer_id] if primer_id else b""
        arr = np.array(np.frombuffer(data, np.uint8))
        _ARRAYS[primer_id] = arr
    return arr


def length(primer_id: int) -> int:
    return len(PRIMERS[primer_id]) if primer_id else 0


for _pid, _crc in _CHECKSUMS.items():
    if zlib.crc32(PRIMERS[_pid]) & 0xFFFFFFFF != _crc:
        raise ImportError("puffinzip: the built-in primer %d has been modified; files written with it "
                          "could no longer be decoded" % _pid)
