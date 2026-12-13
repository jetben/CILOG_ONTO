import re

IN_OWL = "output/cilog-ontology-populated.owl"
OUT_OWL = "output/cilog-ontology-populated_subset.owl"

MAX_INDIVIDUALS = 200000  # start with 100000 if needed

start_pat = re.compile(r"<owl:NamedIndividual\b")
end_pat = re.compile(r"</owl:NamedIndividual>")

header = []
body = []
count = 0
inside = False
buf = []

print("Extracting subset OWL...")

with open(IN_OWL, "r", encoding="utf-8", errors="ignore") as f:
    # collect header until first NamedIndividual
    for line in f:
        if start_pat.search(line):
            # stop header before first individual
            break
        header.append(line)

    # now parse individuals from the beginning again
    f.seek(0)

    # skip until first individual
    for line in f:
        if start_pat.search(line):
            inside = True
            buf = [line]
            break

    # collect full individual blocks
    for line in f:
        if inside:
            buf.append(line)
            if end_pat.search(line):
                body.extend(buf)
                buf = []
                inside = False
                count += 1
                if count >= MAX_INDIVIDUALS:
                    break
        else:
            if start_pat.search(line):
                inside = True
                buf = [line]

# write a valid OWL file
with open(OUT_OWL, "w", encoding="utf-8") as out:
    for line in header:
        out.write(line)
    for line in body:
        out.write(line)
    out.write("\n</rdf:RDF>\n")

print("Subset OWL saved:", OUT_OWL)
print("Individuals extracted:", count)