
#!/usr/bin/perl
use strict;
use warnings;

# Check if a file is provided as an argument
if (@ARGV != 1) {
    die "Usage: $0 <input_filename>\n";
}

# Get the input filename from the command-line arguments
my $input_filename = $ARGV[0];

# Open the input file for reading
open(my $in_fh, '<', $input_filename) or die "Cannot open file '$input_filename': $!\n";

# Open the output file for writing
my $output_filename = 'output.txt';
open(my $out_fh, '>', $output_filename) or die "Cannot open file '$output_filename': $!\n";

# Process each line of the file
while (my $line = <$in_fh>) {
    chomp($line); # Remove newline characters
    if ($line =~ /\((\d+),/) {
        print $out_fh "$1\n"; # Write the first number to the output file
    }
}

# Close the file handles
close($in_fh);
close($out_fh);

