/// You are given an array of integers nums and an integer target, return indices
/// of the two numbers such that they add up to target. You may assume that each
/// input would have exactly one solution, and you may not use the same element
/// twice. You can return the answer in any order.
pub fn main() {
    println!("nums = [2,7,11,15], target = 9");
    let r: Vec<i32> = two_sum(Vec::from([2, 7, 11, 15]), 9);
    println!("\tindices = {:?}", r);

}

fn two_sum(nums: Vec<i32>, target: i32) -> Vec<i32> {
    let indices: Vec<i32> = Vec::new();

    indices
}
