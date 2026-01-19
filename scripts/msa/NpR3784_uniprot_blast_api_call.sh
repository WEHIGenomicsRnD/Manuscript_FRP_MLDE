curl --form 'email=<enter_your_email_here>' \
     --form 'sequence=>NpR3784 GAF Domain
MANLDKVLNTTVTEVRQFLQVDRVFMYQFEPDYSGVVVVESVDDRWIAILNTQVQDTYFM
ETRGEEYSHGRIQAIADIYTAGLTECHRDLLTQFQVRANLAVPILQGKKLWGLLVANQLA
APRQWQTWEIDFLKQLAVQVGIAIQQSQL
' \
     --form 'program=blastp' \
     --form 'matrix=BLOSUM62' \
     --form 'alignments=1000' \
     --form 'scores=1000' \
     --form 'exp=10' \
     --form 'hsps=10' \
     --form 'filter=F' \
     --form 'gapalign=true' \
     --form 'compstats=F' \
     --form 'align=0' \
     --form 'stype=protein' \
     --form 'database=uniprotkb_refprotswissprot' \
     https://www.ebi.ac.uk/Tools/services/rest/ncbiblast/run